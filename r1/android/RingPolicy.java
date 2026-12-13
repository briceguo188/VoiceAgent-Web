package org.voiceagent.web.r1;

import java.util.Calendar;
import java.util.Locale;

/** Local wall-clock rule. Unlike an alarm this never starts a dialogue or plays audio. */
final class RingPolicy {
    static final RingPolicy DEFAULT = new RingPolicy(false, 22 * 60, 8 * 60);
    final boolean manualOff;
    final int start, end;

    RingPolicy(boolean manualOff, int start, int end) {
        if (start == end || start < 0 || end < 0 || start >= 1440 || end >= 1440)
            throw new IllegalArgumentException("quiet period");
        this.manualOff = manualOff;
        this.start = start;
        this.end = end;
    }

    static int parse(String time) {
        if (time == null || !time.matches("([01][0-9]|2[0-3]):[0-5][0-9]"))
            throw new IllegalArgumentException("time");
        return Integer.parseInt(time.substring(0, 2)) * 60 + Integer.parseInt(time.substring(3));
    }

    static String clock(int minute) {
        return String.format(Locale.ROOT, "%02d:%02d", minute / 60, minute % 60);
    }

    boolean quiet(Calendar local) {
        if (local.get(Calendar.YEAR) < 2024) return true; // boot before clock sync
        int minute = local.get(Calendar.HOUR_OF_DAY) * 60 + local.get(Calendar.MINUTE);
        return start > end ? minute >= start || minute < end : minute >= start && minute < end;
    }

    boolean allow(Calendar local) {
        return !manualOff && !quiet(local);
    }

    RingPolicy change(String action, String from, String to) {
        switch (action) {
            case "off": return new RingPolicy(true, start, end);
            case "on": return new RingPolicy(false, start, end);
            case "auto": return DEFAULT;
            case "configure": return new RingPolicy(manualOff, parse(from), parse(to));
            default: throw new IllegalArgumentException("action");
        }
    }
}
