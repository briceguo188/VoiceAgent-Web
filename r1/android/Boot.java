package org.voiceagent.web.r1;

import android.content.*;

public final class Boot extends BroadcastReceiver {
    @Override public void onReceive(Context context, Intent intent) {
        if ((Intent.ACTION_BOOT_COMPLETED.equals(intent.getAction()) ||
                Intent.ACTION_MY_PACKAGE_REPLACED.equals(intent.getAction())) &&
                context.getSharedPreferences("device", Context.MODE_PRIVATE).contains("key"))
            context.startService(new Intent(context, Speaker.class));
    }
}
