package org.voiceagent.web.r1;

import android.media.*;
import android.os.*;
import com.k2fsa.sherpa.onnx.*;
import java.io.*;
import java.util.Arrays;

/** Offline wake detection. Only send audio for an active locally initiated turn. */
final class Microphone implements Runnable {
    private final Speaker speaker;
    private final boolean arrayEnabled;
    private final KeywordSpotterConfig config = new KeywordSpotterConfig();
    private final int[] sources = {MediaRecorder.AudioSource.MIC,
        MediaRecorder.AudioSource.VOICE_RECOGNITION, MediaRecorder.AudioSource.DEFAULT};

    Microphone(Speaker speaker, boolean array, float threshold, float score) {
        this.speaker = speaker;
        arrayEnabled = array;
        OnlineTransducerModelConfig model = config.getModelConfig().getTransducer();
        model.setEncoder("encoder.onnx");
        model.setDecoder("decoder.onnx");
        model.setJoiner("joiner.onnx");
        config.getModelConfig().setTokens("tokens.txt");
        config.getModelConfig().setNumThreads(2);
        config.setKeywordsFile("keywords.txt");
        config.setKeywordsThreshold(threshold);
        config.setKeywordsScore(score);
        config.setNumTrailingBlanks(1);
    }

    @Override public void run() {
        try {
            KeywordSpotter spot = new KeywordSpotter(speaker.getAssets(), config);
            try {
                if (arrayEnabled) capture(spot, true, 0);
                int index = 0;
                while (speaker.running) {
                    capture(spot, false, sources[index]);
                    index = (index + 1) % sources.length;
                    if (speaker.running) SystemClock.sleep(800);
                }
            } finally { spot.release(); }
        } catch (RuntimeException | LinkageError unavailable) {
            speaker.status("wake-unavailable");
        }
    }

    private void capture(KeywordSpotter spot, boolean array, int source) {
        ArraySource vendor = null;
        AudioRecord mic = null;
        OnlineStream stream = null;
        try {
            if (array) {
                vendor = new ArraySource(speaker);
                vendor.open();
            } else {
                int min = AudioRecord.getMinBufferSize(16000, AudioFormat.CHANNEL_IN_MONO,
                        AudioFormat.ENCODING_PCM_16BIT);
                mic = new AudioRecord(source, 16000, AudioFormat.CHANNEL_IN_MONO,
                        AudioFormat.ENCODING_PCM_16BIT, Math.max(8192, min * 2));
                mic.startRecording();
                if (mic.getRecordingState() != AudioRecord.RECORDSTATE_RECORDING) return;
            }
            short[] raw = new short[FrontEnd.BLOCK];
            float[] kw = new float[raw.length];
            boolean ready = false;
            int mode = 0;
            FrontEnd front = new FrontEnd();
            while (speaker.running) {
                int n = array ? vendor.read(raw) : mic.read(raw, 0, raw.length);
                if (n <= 0) return;
                if (front.ready(raw, n) && !ready) {
                    speaker.status(array ? "4mic-aec" : "sw-aec");
                    ready = true;
                }
                long now = SystemClock.elapsedRealtime();
                boolean active = speaker.capturing(now);
                if (array && (active ? 1 : 0) != mode) {
                    mode = active ? 1 : 0;
                    vendor.mode(mode);
                }
                if (active) {
                    if (!speaker.speaking && now >= speaker.mutedUntil) speaker.audio(raw, n);
                    continue;
                }
                if (!speaker.connected || now < speaker.mutedUntil) {
                    if (stream != null) { stream.release(); stream = null; }
                    continue;
                }
                if (stream == null) stream = spot.createStream("");
                if (!array && speaker.speaking) speaker.echo.cancelForKws(raw, n, kw, now);
                else for (int i = 0; i < n; i++) kw[i] = raw[i] / 32768f;
                front.boost(kw, n);
                stream.acceptWaveform(n == kw.length ? kw : Arrays.copyOf(kw, n), 16000);
                while (spot.isReady(stream)) {
                    spot.decode(stream);
                    if (!spot.getResult(stream).getKeyword().isEmpty()) {
                        stream.release();
                        stream = null;
                        speaker.wake();
                        break;
                    }
                }
            }
        } catch (Exception | LinkageError unavailable) {
            // Try the next public AudioRecord source, never relax the OS permissions.
        } finally {
            if (stream != null) stream.release();
            if (vendor != null) vendor.close();
            if (mic != null) mic.release();
            speaker.status("waiting");
        }
    }
}
