package org.voiceagent.web.r1;

import java.io.IOException;
import java.util.Arrays;
import java.util.Random;

/** Synthetic input only. Run with a JDK; no Android SDK, real microphone or models needed. */
public final class FrontEndTest {
    static void require(boolean ok) {
        if (!ok) throw new AssertionError();
    }

    public static void main(String[] args) throws IOException {
        byte[] stereo = {1, 2, 3, 4, 0, -128, 5, 6, -1, 127, 7, 8};
        short[] first = new short[3];
        FrontEnd.firstChannel(stereo, first);
        require(Arrays.equals(first, new short[]{513, -32768, 32767}));
        try {
            FrontEnd.firstChannel(new byte[13], first);
            throw new AssertionError();
        } catch (IllegalArgumentException expected) {}

        int n = FrontEnd.BLOCK;
        FrontEnd src = new FrontEnd();
        float[] wave = new float[n];
        for (int i = 0; i < 120; i++) {
            Arrays.fill(wave, .012f);
            src.boost(wave, n);
        }
        require(wave[0] > .03f && wave[0] <= .031201f);
        wave[0] = 1f;
        wave[1] = -1f;
        src.boost(wave, n);
        require(wave[0] == 1f && wave[1] == -1f);
        Arrays.fill(wave, 0f);
        src.boost(wave, n);
        require(wave[0] == 0);

        short[] raw = new short[n];
        for (int i = 0; i < 299; i++) require(!src.ready(raw, n));
        raw[0] = 1;
        require(src.ready(raw, n));
        raw[0] = 0;
        for (int i = 0; i < 299; i++) require(!src.ready(raw, n));
        try {
            src.ready(raw, n);
            throw new AssertionError();
        } catch (IOException expected) {}

        // An exact delayed echo cancels, but stale references must not erase speech.
        RefEcho echo = new RefEcho();
        Random rng = new Random(123);
        byte[] pcm = new byte[3 * n];
        for (int i = 0; i < n; i += 2) {
            int a = rng.nextInt(22001) - 11000, b = rng.nextInt(22001) - 11000;
            raw[i] = (short)a;
            raw[i+1] = (short)b;
            int pos = i * 3;
            for (int sample : new int[]{a, b, b}) {
                pcm[pos++] = (byte)sample;
                pcm[pos++] = (byte)(sample >> 8);
            }
        }
        echo.feedSpeech24k(pcm, 1000);
        echo.cancelForKws(raw, n, wave, 1100);
        for (float value : wave) require(Math.abs(value) < .0001f);
        echo.cancelForKws(raw, n, wave, 1500);
        for (int i = 0; i < n; i++) require(wave[i] == raw[i] / 32768f);
        System.out.println("FrontEnd and reference echo tests passed");
    }
}
