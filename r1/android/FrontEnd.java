package org.voiceagent.web.r1;

/** Mono PCM16 at 16 kHz. Only the KWS copy receives the far-field gain. */
final class FrontEnd {
    static final int BLOCK = 640;
    private float gain = 1;
    private int zeros;

    static void firstChannel(byte[] interleaved, short[] mono) {
        if (interleaved.length != mono.length * 4) throw new IllegalArgumentException();
        for (int i = 0; i < mono.length; i++)
            mono[i] = (short)((interleaved[4*i] & 255) | (interleaved[4*i+1] << 8));
    }

    boolean ready(short[] input, int count) throws java.io.IOException {
        for (int i = 0; i < count; i++) {
            if (input[i] != 0) {
                zeros = 0;
                return true;
            }
        }
        zeros += count;
        if (zeros >= 12 * 16000) throw new java.io.IOException("silent source");
        return false;
    }

    void boost(float[] samples, int count) {
        double sum = 0;
        for (int i = 0; i < count; i++) sum += samples[i] * samples[i];
        float rms = (float)Math.sqrt(sum / count);
        float target = rms > .002f && rms < .075f ? Math.min(2.6f, .075f / rms) : 1f;
        gain += (target - gain) * (target < gain ? .35f : .10f);
        if (gain > 1.02f)
            for (int i = 0; i < count; i++)
                samples[i] = Math.max(-1f, Math.min(1f, samples[i] * gain));
    }
}
