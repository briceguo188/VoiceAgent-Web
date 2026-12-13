package org.voiceagent.web.r1;

import android.content.*;
import android.os.*;
import java.lang.reflect.Method;
import java.util.Calendar;
import okhttp3.WebSocket;
import org.json.JSONObject;

/** Only the normal, vendor-published Android system service. Never write device files.
 * A successful submission is not a hardware readback. */
final class RingLight {
    private final Context context;
    private final HandlerThread worker = new HandlerThread("R1-Ring");
    private final Handler queue;
    private final SharedPreferences prefs;
    private RingPolicy policy = RingPolicy.DEFAULT;
    private volatile boolean stopped;
    private boolean registered;
    private Object service;
    private Method send;
    private Boolean last;
    private final BroadcastReceiver clock = new BroadcastReceiver() {
        @Override public void onReceive(Context c, Intent i) { queue.post(tick); }
    };
    private final Runnable tick = new Runnable() {
        @Override public void run() {
            queue.removeCallbacks(this);
            if (stopped || send == null) return;
            apply(Calendar.getInstance(), false);
            // Speaker already holds a partial wake lock. Align to the next local minute
            // even when the clock was corrected, without creating new wakeup alarms.
            if (!stopped && send != null)
                queue.postDelayed(this, 60000L - System.currentTimeMillis() % 60000L);
        }
    };

    RingLight(Context context) {
        this.context = context.getApplicationContext();
        prefs = this.context.getSharedPreferences("r1_ring", Context.MODE_PRIVATE);
        worker.start();
        queue = new Handler(worker.getLooper());
        queue.post(this::start);
    }

    private void start() {
        try {
            if (stopped || Build.VERSION.SDK_INT != 22
                    || !Build.VERSION.INCREMENTAL.matches(".*(?<![0-9])3448(?![0-9]).*")) return;
            Object candidate = context.getSystemService("msgcenter");
            if (candidate == null || !candidate.getClass().getName().equals("android.os.MessageDispatchManager"))
                return;
            Method method = candidate.getClass().getMethod("sendMessage",
                    int.class, int.class, int.class, Parcelable.class);
            if (method.getReturnType() != void.class) return;
            policy = new RingPolicy(prefs.getBoolean("off", false),
                    prefs.getInt("start", RingPolicy.DEFAULT.start), prefs.getInt("end", RingPolicy.DEFAULT.end));
            service = candidate;
            send = method;
            IntentFilter times = new IntentFilter(Intent.ACTION_TIME_CHANGED);
            times.addAction(Intent.ACTION_TIMEZONE_CHANGED);
            context.registerReceiver(clock, times, null, queue);
            registered = true;
            tick.run();
        } catch (Exception | LinkageError ignored) { unsupported(); }
    }

    private void unsupported() {
        send = null;
        service = null;
        queue.removeCallbacks(tick);
        if (registered) {
            try { context.unregisterReceiver(clock); } catch (RuntimeException ignored) {}
            registered = false;
        }
    }

    private boolean apply(Calendar now, boolean force) {
        if (stopped || send == null) return false;
        boolean allowed = policy.allow(now);
        if (allowed && Boolean.TRUE.equals(last) && !force) return true;
        try {
            // 3448: ambient colour and idle ring. No Wi-Fi, alarm, mic or volume messages.
            send.invoke(service, 4, 64, allowed ? 1 : 0, null);
            if (!allowed) send.invoke(service, 4096, 100, 1, null);
            last = allowed;
            return true;
        } catch (Exception | LinkageError denied) {
            unsupported();
            return false;
        }
    }

    // Reassert quiet mode on state changes, never on the recorder thread.
    void activity() {
        if (!stopped) queue.post(() -> {
            Calendar now = Calendar.getInstance();
            if (!policy.allow(now)) apply(now, false);
        });
    }

    void ready(WebSocket ws) {
        if (!stopped) queue.post(() -> {
            if (!stopped) ws.send("{\"type\":\"light.ready\",\"version\":1,\"supported\":" +
                    (send != null) + "}");
        });
    }

    void request(WebSocket ws, JSONObject message) {
        String id = message.optString("request_id", "");
        if (stopped || !id.matches("[0-9a-f]{32}")) return;
        queue.post(() -> {
            if (stopped) return;
            try {
                JSONObject response = new JSONObject().put("type","light.result").put("request_id",id);
                try {
                    String action = message.getString("action");
                    boolean change = !"get".equals(action);
                    if (send == null) {
                        response.put("status", "unsupported");
                    } else {
                        if (message.length() != ("configure".equals(action) ? 5 : 3))
                            throw new IllegalArgumentException("fields");
                        if (change) {
                            RingPolicy next = policy.change(action, message.optString("quiet_start"),
                                    message.optString("quiet_end"));
                            if (!prefs.edit().putBoolean("off", next.manualOff)
                                    .putInt("start", next.start).putInt("end", next.end).commit())
                                throw new IllegalStateException("storage");
                            policy = next;
                        }
                        Calendar now = Calendar.getInstance();
                        if (change && !apply(now, true)) response.put("status", "unsupported");
                        else response.put("status", change ? "submitted" : "policy")
                                .put("mode", policy.manualOff ? "off" : "auto")
                                .put("quiet_start", RingPolicy.clock(policy.start))
                                .put("quiet_end", RingPolicy.clock(policy.end))
                                .put("quiet", policy.quiet(now)).put("target_on", policy.allow(now));
                    }
                } catch (Exception e) { response.put("status", "error"); }
                if (!stopped) ws.send(response.toString());
            } catch (Exception ignored) { /* No confirmation on a closed socket. */ }
        });
    }

    void close() {
        stopped = true;
        queue.post(() -> { unsupported(); worker.quit(); });
    }
}
