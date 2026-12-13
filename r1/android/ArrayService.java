package org.voiceagent.web.r1;

import android.app.Service;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.os.*;
import com.unisound.jni.Uni4micHalJNI;
import java.io.*;

/**
 * Optional firmware adapter. A vendor native crash must not kill the speaker.
 * Only a private Binder transfers the pipe; the process has the app's normal UID.
 */
public final class ArrayService extends Service {
    static final int OPEN = 1, MODE = 2;
    private volatile boolean stopped;
    private volatile int requested;
    private Thread worker;
    private final Messenger control = new Messenger(new Handler(Looper.getMainLooper(), msg -> {
        if (msg.what == MODE) requested = msg.arg1 == 1 ? 1 : 0;
        if (msg.what == OPEN && worker == null && !stopped) {
            ParcelFileDescriptor pipe = msg.getData().getParcelable("pipe");
            if (pipe != null) {
                worker = new Thread(() -> runArray(pipe), "R1-HAL");
                worker.start();
            }
        }
        return true;
    }));

    @Override public IBinder onBind(Intent intent) { return control.getBinder(); }

    private void runArray(ParcelFileDescriptor pipe) {
        try (OutputStream out = new ParcelFileDescriptor.AutoCloseOutputStream(pipe)) {
            if (checkCallingOrSelfPermission(android.Manifest.permission.RECORD_AUDIO)
                    != PackageManager.PERMISSION_GRANTED || !Uni4micHalJNI.load()) return;
            Uni4micHalJNI hal = new Uni4micHalJNI();
            if (hal.initHal(1) != 0) return;
            long handle = 0;
            try {
                if (hal.close4MicAlgorithm(0) != 0 || hal.set4MicWakeUpStatus(0) != 0) return;
                hal.set4MicDebugMode(0);
                handle = hal.openAudioIn(2);
                if (handle == 0 || handle == -1 || hal.startRecorder(handle) != 0) return;
                byte[] pcm = new byte[FrontEnd.BLOCK * 4];
                int mode = 0;
                while (!stopped) {
                    if (requested != mode) {
                        mode = requested;
                        if (hal.set4MicWakeUpStatus(mode) != 0) return;
                    }
                    int n = hal.readData(handle, pcm, pcm.length);
                    if (n <= 0 || n > pcm.length || n % 4 != 0) return;
                    out.write(pcm, 0, n);
                }
            } finally {
                if (handle != 0 && handle != -1) {
                    hal.stopRecorder(handle);
                    hal.closeAudioIn(handle);
                }
                hal.releaseHal();
            }
        } catch (IOException | LinkageError | RuntimeException ignored) {
            // EOF signals the caller to retry through AudioRecord.
        }
    }

    @Override public void onDestroy() {
        stopped = true;
        super.onDestroy();
        // A stuck native read must release the mic. This is our own dedicated process.
        if (worker != null) new Handler(Looper.getMainLooper()).postDelayed(() -> {
            if (worker.isAlive()) android.os.Process.killProcess(android.os.Process.myPid());
        }, 800);
    }
}
