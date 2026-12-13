package org.voiceagent.web.r1;

import android.app.*;
import android.content.*;
import android.media.*;
import android.os.*;
import android.util.Log;
import java.io.*;
import java.security.KeyStore;
import java.security.cert.CertificateFactory;
import java.util.concurrent.*;
import javax.net.ssl.*;
import okhttp3.*;
import okio.ByteString;
import org.json.JSONObject;

public final class Speaker extends Service {
    private static final String TAG = "VoiceAgentR1";
    private final Pairing pairing = new Pairing();
    private final Handler main = new Handler(Looper.getMainLooper());
    private final ExecutorService speech = Executors.newSingleThreadExecutor();
    final RefEcho echo = new RefEcho();
    volatile boolean running, connected, speaking;
    volatile long mutedUntil;
    private volatile int generation;
    private volatile String mode = "waiting";
    private String host, token;
    private OkHttpClient client;
    private WebSocket socket;
    private volatile RingLight ring;
    private PowerManager.WakeLock lock;
    private AudioTrack track;
    private boolean allowAudio, announcing;
    private long until;
    private int turn, queued, frames;

    @Override public IBinder onBind(Intent i) { return null; }
    @Override protected synchronized void dump(FileDescriptor fd, PrintWriter out, String[] args) {
        pairing.describe(out);
        if (running) out.println("R1STATE connected=" + connected + " mic=" + mode);
    }
    private static long now() { return SystemClock.elapsedRealtime(); }

    private String asset(String path) throws IOException {
        try (BufferedReader in = new BufferedReader(new InputStreamReader(getAssets().open(path), "UTF-8"))) {
            return in.readLine();
        }
    }

    @Override public synchronized int onStartCommand(Intent intent, int flags, int id) {
        if (running) return START_STICKY;
        try {
            SharedPreferences pref = getSharedPreferences("device", MODE_PRIVATE);
            if (!pref.contains("key") && intent != null) {
                String begin = intent.getStringExtra("pair_begin");
                if (begin != null) {
                    pairing.begin(begin);
                    main.postDelayed(() -> stopSelf(id), 90000);
                    return START_NOT_STICKY;
                }
                String encrypted = intent.getStringExtra("pair_cipher");
                if (encrypted != null) pairing.finish(encrypted, pref);
            }
            token = pref.getString("key", "");
            if (!token.matches("[0-9a-f]{64}")) throw new IOException();
            host = asset("host.txt");
            if (!host.matches("[0-9.]+:8445")) throw new IOException();
            JSONObject config = new JSONObject(asset("wake.json"));
            Microphone mic = new Microphone(this, config.getBoolean("array"),
                    (float)config.getDouble("threshold"), (float)config.getDouble("score"));
            KeyStore keys = KeyStore.getInstance(KeyStore.getDefaultType());
            keys.load(null);
            try (InputStream in = getAssets().open("gateway.pem")) {
                keys.setCertificateEntry("gateway", CertificateFactory.getInstance("X.509").generateCertificate(in));
            }
            TrustManagerFactory tm = TrustManagerFactory.getInstance(TrustManagerFactory.getDefaultAlgorithm());
            tm.init(keys);
            SSLContext tls = SSLContext.getInstance("TLS");
            tls.init(null, tm.getTrustManagers(), null);
            client = new OkHttpClient.Builder()
                    .sslSocketFactory(tls.getSocketFactory(), (X509TrustManager)tm.getTrustManagers()[0])
                    .followRedirects(false).followSslRedirects(false)
                    .pingInterval(15, TimeUnit.SECONDS).readTimeout(40, TimeUnit.SECONDS).build();
            startForeground(29, new Notification.Builder(this)
                    .setSmallIcon(android.R.drawable.ic_btn_speak_now)
                    .setContentTitle("VoiceAgent Web · R1").setContentText("本地唤醒已启用").build());
            lock = ((PowerManager)getSystemService(POWER_SERVICE))
                    .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, TAG);
            lock.acquire();
            running = true;
            try { ring = new RingLight(this); }
            catch (RuntimeException | LinkageError ignored) { Log.w(TAG, "Ring unavailable"); }
            connect();
            new Thread(mic, "R1-Mic").start();
            return START_STICKY;
        } catch (Exception | LinkageError error) {
            Log.w(TAG, "Check pairing, local assets and permissions");
            stopSelf();
            return START_NOT_STICKY;
        }
    }

    private synchronized void connect() {
        if (!running) return;
        Request req = new Request.Builder().url("https://" + host + "/r1")
                .header("Authorization", "Bearer " + token).build();
        socket = client.newWebSocket(req, new WebSocketListener() {
            @Override public void onMessage(WebSocket ws, String data) {
                try { event(ws, new JSONObject(data)); }
                catch (Exception ignored) { ws.close(1008, "protocol"); }
            }
            @Override public void onMessage(WebSocket ws, ByteString bytes) { play(ws, bytes); }
            @Override public void onFailure(WebSocket ws, Throwable e, Response r) { lost(ws); }
            @Override public void onClosing(WebSocket ws, int code, String reason) {
                ws.close(1000, ""); lost(ws);
            }
            @Override public void onClosed(WebSocket ws, int code, String reason) { lost(ws); }
        });
    }

    private synchronized void lost(WebSocket ws) {
        if (socket != ws || !running) return;
        socket = null;
        connected = false;
        allowAudio = false;
        stopTurn();
        main.postDelayed(this::connect, 3500);
    }

    synchronized void status(String status) {
        mode = status;
        if (connected) socket.send("{\"type\":\"mic.status\",\"mode\":\"" + mode + "\"}");
    }

    synchronized boolean capturing(long time) {
        if (until != 0 && time >= until) {
            until = 0;
            if (connected) signal("sleep");
        }
        return connected && allowAudio && time < until;
    }

    synchronized void audio(short[] samples, int n) {
        if (!capturing(now()) || speaking || socket.queueSize() > 32000) return;
        byte[] pcm = new byte[n * 2];
        for (int j = 0; j < n; j++) {
            pcm[2*j] = (byte)samples[j];
            pcm[2*j+1] = (byte)(samples[j] >> 8);
        }
        socket.send(ByteString.of(pcm));
    }

    private boolean signal(String type) {
        return socket.send("{\"type\":\"" + type + "\",\"turn\":" + turn + "}");
    }

    synchronized void wake() {
        if (!connected) return;
        stopTurn();
        turn = turn == Integer.MAX_VALUE ? 1 : turn + 1;
        if (signal("wake")) {
            if (allowAudio) until = now() + 16000;
            else mutedUntil = now() + 500;
        }
    }

    private synchronized void event(WebSocket ws, JSONObject msg) throws Exception {
        if (socket != ws || !running) return;
        String type = msg.getString("type");
        if ("session.ready".equals(type) && !connected) {
            allowAudio = msg.getBoolean("uplink");
            connected = true;
            status(mode);
            if (ring != null) ring.ready(ws);
            if (allowAudio) ws.send("{\"type\":\"alarm.ready\",\"version\":1}");
            return;
        }
        if (connected && "light.request".equals(type)) {
            if (ring != null) ring.request(ws, msg);
            return;
        }
        // A paired gateway may play a notice without opening the mic or creating a turn.
        if (connected && allowAudio && "alarm.start".equals(type)) {
            if (!capturing(now()) && !speaking) {
                announcing = speaking = true;
                if (ring != null) ring.activity();
            }
            return;
        }
        if (announcing && "alarm.stream_done".equals(type)) {
            int gen = generation;
            speech.execute(() -> output(gen, null));
            return;
        }
        if (announcing && "error".equals(type)) {
            stopTurn();
            return;
        }
        if (!connected || turn == 0 || msg.optInt("turn") != turn) return;
        if (ring != null && ("awake".equals(type) || "speech.start".equals(type))) ring.activity();
        switch (type) {
            case "awake":
                if (!allowAudio) {
                    ToneGenerator tone = new ToneGenerator(AudioManager.STREAM_MUSIC, 24);
                    tone.startTone(ToneGenerator.TONE_PROP_BEEP, 90);
                    main.postDelayed(tone::release, 250);
                }
                break;
            case "turn.accepted": until = 0; break;
            case "speech.start":
                if (!allowAudio || speaking) return;
                until = 0;
                speaking = true;
                break;
            case "speech.stream_done":
                if (speaking) {
                    int gen = generation;
                    speech.execute(() -> output(gen, null));
                }
                break;
            case "voice.exit":
            case "error": stopTurn(); break;
        }
    }

    private synchronized void play(WebSocket ws, ByteString bytes) {
        if (!running || !connected || socket != ws || !speaking) return;
        int n = bytes.size(), gen = generation;
        if (n < 2 || n > 8192 || n % 2 != 0 || queued + n > 48000 * 6) {
            stopTurn();
            return;
        }
        queued += n;
        speech.execute(() -> output(gen, bytes.toByteArray()));
    }

    private void output(int gen, byte[] bytes) {
        if (generation != gen) return;
        try {
            if (bytes != null) {
                if (track == null) {
                    int min = AudioTrack.getMinBufferSize(24000, AudioFormat.CHANNEL_OUT_MONO,
                            AudioFormat.ENCODING_PCM_16BIT);
                    track = new AudioTrack(AudioManager.STREAM_MUSIC, 24000, AudioFormat.CHANNEL_OUT_MONO,
                            AudioFormat.ENCODING_PCM_16BIT, Math.max(8192, min * 2), AudioTrack.MODE_STREAM);
                    track.play();
                    byte[] pad = new byte[8640]; // 180 ms amp warm-up
                    frames = Math.max(0, track.write(pad, 0, pad.length)) / 2;
                }
                echo.feedSpeech24k(bytes, now());
                int pos = 0;
                while (gen == generation && pos < bytes.length) {
                    int n = track.write(bytes, pos, bytes.length - pos);
                    if (n <= 0) throw new IllegalStateException();
                    pos += n;
                    frames += n / 2;
                }
                synchronized (this) { if (gen == generation) queued -= bytes.length; }
                return;
            }
            long deadline = now() + 3000;
            while (gen == generation && track != null && track.getPlaybackHeadPosition() < frames &&
                    now() < deadline) SystemClock.sleep(15);
        } catch (RuntimeException ignored) { Log.w(TAG, "audio output unavailable"); }
        synchronized (this) {
            if (gen != generation) return;
            stopTurn();
            mutedUntil = now() + 320;
        }
    }

    private void stopTurn() {
        until = 0;
        generation++;
        queued = 0;
        announcing = speaking = false;
        echo.reset();
        speech.execute(() -> {
            if (track != null) { track.release(); track = null; }
            frames = 0;
        });
    }

    @Override public synchronized void onDestroy() {
        running = connected = false;
        if (ring != null) ring.close();
        if (socket != null) socket.cancel();
        pairing.clear();
        stopTurn();
        speech.shutdown();
        main.removeCallbacksAndMessages(null);
        if (lock != null && lock.isHeld()) lock.release();
        super.onDestroy();
    }
}
