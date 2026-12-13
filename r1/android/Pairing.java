package org.voiceagent.web.r1;

import android.content.*;
import android.os.SystemClock;
import android.util.Base64;
import java.io.*;
import java.security.*;
import javax.crypto.Cipher;

/** A single 90 s pairing challenge. Only the DUMP-protected service can initiate it. */
final class Pairing {
    private KeyPair keys;
    private String nonce;
    private long expires;

    void begin(String value) throws Exception {
        if (!value.matches("[0-9a-f]{32}")) throw new IOException("invalid nonce");
        KeyPairGenerator generator = KeyPairGenerator.getInstance("RSA");
        generator.initialize(2048);
        keys = generator.generateKeyPair();
        nonce = value;
        expires = SystemClock.elapsedRealtime() + 90000;
    }

    void describe(PrintWriter out) {
        if (keys != null && SystemClock.elapsedRealtime() < expires)
            out.println("R1PAIR " + nonce + " " + Base64.encodeToString(
                    keys.getPublic().getEncoded(), Base64.NO_WRAP));
    }

    void clear() {
        keys = null;
        nonce = null;
        expires = 0;
    }

    void finish(String encrypted, SharedPreferences preferences) throws Exception {
        KeyPair current = keys;
        String prefix = nonce + ":";
        boolean valid = current != null && SystemClock.elapsedRealtime() < expires;
        clear();
        if (!valid || encrypted.length() > 360) throw new IOException("expired challenge");
        // Android 5.1's supported OAEP variant for this short random credential.
        Cipher rsa = Cipher.getInstance("RSA/ECB/OAEPWithSHA-1AndMGF1Padding");
        rsa.init(Cipher.DECRYPT_MODE, current.getPrivate());
        byte[] bytes = rsa.doFinal(Base64.decode(encrypted, Base64.NO_WRAP));
        try {
            String data = new String(bytes, "US-ASCII");
            if (!data.startsWith(prefix) || !data.substring(prefix.length()).matches("[0-9a-f]{64}") ||
                    !preferences.edit().putString("key", data.substring(prefix.length())).commit())
                throw new IOException("invalid pairing");
        } finally { java.util.Arrays.fill(bytes, (byte)0); }
    }
}
