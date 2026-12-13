package org.voiceagent.web.r1;

import java.util.Calendar;
import java.util.TimeZone;

/** Exercises the local policy independently of an Android device or a network client. */
public final class RingPolicyTest {
    static Calendar at(int hour, int minute) {
        Calendar now = Calendar.getInstance(TimeZone.getTimeZone("Asia/Shanghai"));
        now.set(2026, Calendar.DECEMBER, 13, hour, minute, 0);
        return now;
    }

    static void check(boolean value) {
        if (!value) throw new AssertionError();
    }

    public static void main(String[] args) {
        RingPolicy p = RingPolicy.DEFAULT;
        check(p.allow(at(21, 59)));
        check(!p.allow(at(22, 0)) && !p.allow(at(0, 0)) && !p.allow(at(7, 59)));
        check(p.allow(at(8, 0)));
        Calendar unknown = at(12, 0);
        unknown.set(Calendar.YEAR, 1970);
        check(!p.allow(unknown));
        RingPolicy disabled = p.change("off", null, null);
        check(!disabled.allow(at(12, 0)));
        RingPolicy resumed = disabled.change("on", null, null);
        check(!resumed.allow(at(23, 0)) && resumed.allow(at(10, 0)));
        RingPolicy altered = disabled.change("configure", "09:07", "11:16");
        check(!altered.allow(at(12, 3)));
        altered = altered.change("on", null, null);
        check(altered.allow(at(9, 6)) && !altered.allow(at(9, 7)) &&
                !altered.allow(at(11, 15)) && altered.allow(at(11, 16)));
        check(RingPolicy.clock(altered.start).equals("09:07"));
        check(altered.change("auto", null, null) == RingPolicy.DEFAULT);
        for (String bad : new String[]{"07:00", "24:00", "1:23", "03:60", "12:01\n", "99:99", null}) {
            try {
                p.change("configure", bad, "07:00");
                throw new AssertionError();
            } catch (IllegalArgumentException correct) {}
        }
        for (int i = 0; i < 1440; ++i) {
            check(p.allow(at(i / 60, i % 60)) == (i >= 480 && i < 1320));
            check(RingPolicy.parse(RingPolicy.clock(i)) == i);
        }
        System.out.println("Ring policy: all minute boundaries OK");
    }
}
