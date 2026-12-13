package org.voiceagent.web.r1;

import android.content.*;
import android.os.*;
import android.system.*;
import java.io.*;
import java.util.concurrent.*;

/** One local read-only pipe, no open microphone port, no network debugging helper. */
final class ArraySource implements Closeable, ServiceConnection {
    private final Context context;
    private final CountDownLatch ready = new CountDownLatch(1);
    private final byte[] block = new byte[FrontEnd.BLOCK * 4];
    private final StructPollfd[] poll = {new StructPollfd()};
    private volatile Messenger control;
    private InputStream in;
    private boolean bound;

    ArraySource(Context context) { this.context = context; }

    @Override public void onServiceConnected(ComponentName name, IBinder binder) {
        control = new Messenger(binder);
        ready.countDown();
    }

    @Override public void onServiceDisconnected(ComponentName name) { control = null; }

    void open() throws Exception {
        bound = context.bindService(new Intent(context, ArrayService.class), this, Context.BIND_AUTO_CREATE);
        if (!bound || !ready.await(3, TimeUnit.SECONDS) || control == null)
            throw new IOException("array unavailable");
        ParcelFileDescriptor[] pipe = ParcelFileDescriptor.createPipe();
        in = new ParcelFileDescriptor.AutoCloseInputStream(pipe[0]);
        poll[0].fd = pipe[0].getFileDescriptor();
        poll[0].events = (short)OsConstants.POLLIN;
        try (ParcelFileDescriptor writer = pipe[1]) {
            Message msg = Message.obtain(null, ArrayService.OPEN);
            msg.getData().putParcelable("pipe", writer);
            control.send(msg);
        }
    }

    int read(short[] raw) throws Exception {
        int offset = 0;
        long deadline = SystemClock.elapsedRealtime() + 3000;
        while (offset < block.length) {
            int left = (int)(deadline - SystemClock.elapsedRealtime());
            if (left <= 0 || Os.poll(poll, left) <= 0) throw new IOException("array timeout");
            int n = in.read(block, offset, block.length - offset);
            if (n <= 0) throw new EOFException();
            offset += n;
        }
        FrontEnd.firstChannel(block, raw);
        return raw.length;
    }

    void mode(int value) {
        Messenger target = control;
        if (target != null) try {
            target.send(Message.obtain(null, ArrayService.MODE, value, 0));
        } catch (RemoteException ignored) {}
    }

    @Override public void close() {
        if (in != null) try { in.close(); } catch (IOException ignored) {}
        if (bound) context.unbindService(this);
        control = null;
    }
}
