/*
 * tui.c — pure-C11 live ANSI terminal UI and output renderer for the
 * Sparkles monitor CLI (sparkles top).
 *
 * Zero dependencies beyond C11/POSIX (termios, sys/ioctl, signal, poll,
 * unistd). No ncurses. Flicker-free frame assembly via a growable in-memory
 * buffer flushed with synchronized output (DEC private mode 2026).
 *
 * Public entry points (declared in sparkles_cli.h):
 *   sparkles_run_top              — interactive loop + non-interactive modes
 *   sparkles_render_snapshot_once — one human-readable frame to any FILE*
 *   sparkles_print_snapshot_json  — one compact JSON document to any FILE*
 */

#include "sparkles_cli.h"

#include <ctype.h>
#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#include <sys/ioctl.h>

/* ========================================================================== */
/* Section 1: FrameBuf — growable in-memory string buffer                      */
/* ========================================================================== */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} FrameBuf;

static void fb_init(FrameBuf *fb) {
    fb->data = NULL;
    fb->len  = 0;
    fb->cap  = 0;
}

static void fb_free(FrameBuf *fb) {
    free(fb->data);
    fb->data = NULL;
    fb->len  = 0;
    fb->cap  = 0;
}

static bool fb_reserve(FrameBuf *fb, size_t extra) {
    if (fb->len + extra + 1 <= fb->cap) {
        return true;
    }
    size_t ncap = fb->cap ? fb->cap : 4096;
    while (ncap < fb->len + extra + 1) {
        ncap *= 2;
    }
    char *nb = (char *)realloc(fb->data, ncap);
    if (!nb) {
        return false;
    }
    fb->data = nb;
    fb->cap  = ncap;
    return true;
}

static void fb_appendn(FrameBuf *fb, const char *s, size_t n) {
    if (!fb_reserve(fb, n)) {
        return;
    }
    memcpy(fb->data + fb->len, s, n);
    fb->len += n;
    fb->data[fb->len] = '\0';
}

static void fb_append(FrameBuf *fb, const char *s) {
    fb_appendn(fb, s, strlen(s));
}

static void fb_putc(FrameBuf *fb, char c) {
    if (!fb_reserve(fb, 1)) {
        return;
    }
    fb->data[fb->len++] = c;
    fb->data[fb->len]   = '\0';
}

static void fb_printf(FrameBuf *fb, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list aq;
    va_copy(aq, ap);
    int n = vsnprintf(NULL, 0, fmt, aq);
    va_end(aq);
    if (n < 0) {
        va_end(ap);
        return;
    }
    if (!fb_reserve(fb, (size_t)n)) {
        va_end(ap);
        return;
    }
    vsnprintf(fb->data + fb->len, fb->cap - fb->len, fmt, ap);
    va_end(ap);
    fb->len += (size_t)n;
}

static void fb_repeat(FrameBuf *fb, const char *s, int n) {
    for (int i = 0; i < n; i++) {
        fb_append(fb, s);
    }
}

/* Append server/external string with ASCII control characters (< 0x20 and 0x7f,
 * including ESC) stripped to prevent terminal escape injection. */
static void fb_append_sanitized(FrameBuf *fb, const char *s) {
    if (!s) {
        return;
    }
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p < 0x20u || *p == 0x7fu) {
            continue;
        }
        fb_putc(fb, (char)*p);
    }
}

/* Copy up to dstsz-1 bytes from src into dst, stripping control chars (< 0x20, 0x7f). */
static void sanitize_copy(char *dst, size_t dstsz, const char *src) {
    if (!dst || dstsz == 0u) {
        return;
    }
    size_t w = 0u;
    if (src) {
        for (const unsigned char *p = (const unsigned char *)src;
             *p && w + 1u < dstsz; p++) {
            if (*p < 0x20u || *p == 0x7fu) {
                continue;
            }
            dst[w++] = (char)*p;
        }
    }
    dst[w] = '\0';
}

/* Honor https://no-color.org/: NO_COLOR disables color only when non-empty. */
static bool env_no_color(void) {
    const char *nc = getenv("NO_COLOR");
    return nc && nc[0] != '\0';
}

/* ========================================================================== */
/* Section 2: Terminal helpers                                                 */
/* ========================================================================== */

static int detect_term_cols(void) {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) {
        return (int)ws.ws_col;
    }
    return 0;
}

static int detect_term_rows(void) {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_row > 0) {
        return (int)ws.ws_row;
    }
    return 0;
}

static bool detect_utf8(void) {
    const char *vars[] = { "LC_ALL", "LC_CTYPE", "LANG" };
    for (size_t i = 0; i < sizeof(vars) / sizeof(vars[0]); i++) {
        const char *v = getenv(vars[i]);
        if (!v || !*v) {
            continue;
        }
        if (strstr(v, "UTF-8") || strstr(v, "utf8") ||
            strstr(v, "UTF8") || strstr(v, "utf-8")) {
            return true;
        }
        continue;
    }
    return false;
}

static int write_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, buf + off, len - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN) {
                struct pollfd pfd = { fd, POLLOUT, 0 };
                poll(&pfd, 1, 100);
                continue;
            }
            return -1;
        }
        off += (size_t)n;
    }
    return 0;
}

/* ========================================================================== */
/* Section 3: Signal handling — volatile sig_atomic_t flags only               */
/* ========================================================================== */

static volatile sig_atomic_t g_sigint   = 0;
static volatile sig_atomic_t g_sigterm  = 0;
static volatile sig_atomic_t g_sigwinch = 0;

static void on_sigint(int signo) {
    (void)signo;
    g_sigint = 1;
}

static void on_sigterm(int signo) {
    (void)signo;
    g_sigterm = 1;
}

static void on_sigwinch(int signo) {
    (void)signo;
    g_sigwinch = 1;
}

static void install_signal_handlers(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;

    sa.sa_handler = on_sigint;
    sigaction(SIGINT, &sa, NULL);

    sa.sa_handler = on_sigterm;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGHUP, &sa, NULL);
    sigaction(SIGQUIT, &sa, NULL);

    sa.sa_handler = on_sigwinch;
    sigaction(SIGWINCH, &sa, NULL);

    sa.sa_handler = SIG_IGN;
    sigaction(SIGPIPE, &sa, NULL);
}

/* ========================================================================== */
/* Section 4: Color palette & glyph sets                                       */
/* ========================================================================== */

typedef struct {
    bool        enabled;
    const char *reset;
    const char *bold;
    const char *dim;
    const char *cyan;
    const char *green;
    const char *bcyan;
    const char *yellow;
    const char *red;
    const char *gray;
    const char *white;
    const char *bg_cyan;
} Palette;

static void palette_init(Palette *p, bool color) {
    p->enabled = color;
    p->reset   = color ? "\x1b[0m"       : "";
    p->bold    = color ? "\x1b[1m"       : "";
    p->dim     = color ? "\x1b[2m"       : "";
    p->cyan    = color ? "\x1b[36m"      : "";
    p->green   = color ? "\x1b[32m"      : "";
    p->bcyan   = color ? "\x1b[96m"      : "";
    p->yellow  = color ? "\x1b[33m"      : "";
    p->red     = color ? "\x1b[31m"      : "";
    p->gray    = color ? "\x1b[90m"      : "";
    p->white   = color ? "\x1b[37m"      : "";
    p->bg_cyan = color ? "\x1b[48;5;25m" : "";
}

typedef struct {
    const char *box_tl, *box_tr, *box_bl, *box_br, *box_h, *box_v;
    const char *rnd_tl, *rnd_tr, *rnd_bl, *rnd_br;
    const char *bar_full, *bar_empty;
    const char *spark[8];
    const char *dot_live, *dot_wait, *dot_rec, *paused;
    const char *star;
} Glyphs;

static void glyphs_init(Glyphs *g, bool ascii) {
    if (ascii) {
        g->box_tl = "+"; g->box_tr = "+"; g->box_bl = "+"; g->box_br = "+";
        g->box_h  = "-"; g->box_v  = "|";
        g->rnd_tl = "+"; g->rnd_tr = "+"; g->rnd_bl = "+"; g->rnd_br = "+";
        g->bar_full  = "#";
        g->bar_empty = "-";
        g->spark[0] = "."; g->spark[1] = "_"; g->spark[2] = "-"; g->spark[3] = "=";
        g->spark[4] = ":"; g->spark[5] = "+"; g->spark[6] = "*"; g->spark[7] = "#";
        g->dot_live = "*"; g->dot_wait = "o"; g->dot_rec = ".";
        g->paused   = "||";
        g->star     = "*";
    } else {
        g->box_tl = "\xe2\x94\x8c";
        g->box_tr = "\xe2\x94\x90";
        g->box_bl = "\xe2\x94\x94";
        g->box_br = "\xe2\x94\x98";
        g->box_h  = "\xe2\x94\x80";
        g->box_v  = "\xe2\x94\x82";
        g->rnd_tl = "\xe2\x95\xad";
        g->rnd_tr = "\xe2\x95\xae";
        g->rnd_bl = "\xe2\x95\xb0";
        g->rnd_br = "\xe2\x95\xaf";
        g->bar_full  = "\xe2\x96\x88";
        g->bar_empty = "\xe2\x96\x91";
        g->spark[0] = "\xe2\x96\x81";
        g->spark[1] = "\xe2\x96\x82";
        g->spark[2] = "\xe2\x96\x83";
        g->spark[3] = "\xe2\x96\x84";
        g->spark[4] = "\xe2\x96\x85";
        g->spark[5] = "\xe2\x96\x86";
        g->spark[6] = "\xe2\x96\x87";
        g->spark[7] = "\xe2\x96\x88";
        g->dot_live = "\xe2\x97\x8f";
        g->dot_wait = "\xe2\x97\x8c";
        g->dot_rec  = "\xe2\x97\x8b";
        g->paused   = "\xe2\x9d\x9a\xe2\x9d\x9a";
        g->star     = "\xe2\x9c\xa6";
    }
}

/* ========================================================================== */
/* Section 5: Formatting helpers                                               */
/* ========================================================================== */

static void fmt_count(char *buf, size_t sz, uint64_t v) {
    if (v < 1000u) {
        snprintf(buf, sz, "%llu", (unsigned long long)v);
    } else if (v < 1000000u) {
        snprintf(buf, sz, "%.1fK", (double)v / 1000.0);
    } else if (v < 1000000000ull) {
        snprintf(buf, sz, "%.1fM", (double)v / 1000000.0);
    } else {
        snprintf(buf, sz, "%.1fG", (double)v / 1000000000.0);
    }
}

static void fmt_tokens(char *buf, size_t sz, int64_t v) {
    if (v >= 1000000) {
        double m = (double)v / 1000000.0;
        if (m >= 10.0) {
            snprintf(buf, sz, "%.0fM", m);
        } else {
            snprintf(buf, sz, "%.1fM", m);
        }
    } else if (v >= 1000) {
        snprintf(buf, sz, "%.0fK", (double)v / 1000.0);
    } else {
        snprintf(buf, sz, "%lld", (long long)v);
    }
}

static void fmt_uptime(char *buf, size_t sz, int64_t sec) {
    if (sec < 0) {
        sec = 0;
    }
    int64_t h = sec / 3600;
    int64_t m = (sec % 3600) / 60;
    int64_t s = sec % 60;
    if (h > 0) {
        snprintf(buf, sz, "%lldh%02lldm",
                 (long long)h, (long long)m);
    } else if (m > 0) {
        snprintf(buf, sz, "%lldm%02llds",
                 (long long)m, (long long)s);
    } else {
        snprintf(buf, sz, "%llds", (long long)s);
    }
}

static void fmt_elapsed(char *buf, size_t sz, double ms) {
    if (ms < 0.0) {
        ms = 0.0;
    }
    if (ms < 1000.0) {
        snprintf(buf, sz, "%.0fms", ms);
    } else if (ms < 60000.0) {
        snprintf(buf, sz, "%.1fs", ms / 1000.0);
    } else {
        snprintf(buf, sz, "%.1fm", ms / 60000.0);
    }
}

/* ========================================================================== */
/* Section 6: Visible width & LineList                                         */
/* ========================================================================== */

static int visible_width_n(const char *s, size_t len) {
    int    w = 0;
    size_t i = 0;
    while (i < len) {
        unsigned char c = (unsigned char)s[i];
        if (c == 0x1b && i + 1 < len && s[i + 1] == '[') {
            i += 2;
            while (i < len && !isalpha((unsigned char)s[i])) {
                i++;
            }
            if (i < len) {
                i++;
            }
        } else if (c >= 0x80) {
            w++;
            i++;
            while (i < len && ((unsigned char)s[i] & 0xc0) == 0x80) {
                i++;
            }
        } else {
            w++;
            i++;
        }
    }
    return w;
}

#define MAX_FRAME_LINES 128

typedef struct {
    char *lines[MAX_FRAME_LINES];
    int   widths[MAX_FRAME_LINES];
    int   count;
} LineList;

static void ll_init(LineList *ll) {
    ll->count = 0;
    for (int i = 0; i < MAX_FRAME_LINES; i++) {
        ll->lines[i]  = NULL;
        ll->widths[i] = 0;
    }
}

static void ll_free(LineList *ll) {
    for (int i = 0; i < ll->count; i++) {
        free(ll->lines[i]);
        ll->lines[i] = NULL;
    }
    ll->count = 0;
}

static void ll_from_fb(LineList *ll, const FrameBuf *fb) {
    if (!fb->data) {
        return;
    }
    size_t start = 0;
    for (size_t i = 0; i <= fb->len; i++) {
        if (i == fb->len || fb->data[i] == '\n') {
            if (i == fb->len && start == fb->len) {
                break;
            }
            size_t linelen = i - start;
            char  *line    = (char *)malloc(linelen + 1);
            if (!line) {
                return;
            }
            memcpy(line, fb->data + start, linelen);
            line[linelen] = '\0';
            if (ll->count < MAX_FRAME_LINES) {
                ll->lines[ll->count]  = line;
                ll->widths[ll->count] = visible_width_n(line, linelen);
                ll->count++;
            } else {
                free(line);
            }
            start = i + 1;
        }
    }
}

/* ========================================================================== */
/* Section 7: Sparkline & bar widgets                                          */
/* ========================================================================== */

static void render_sparkline(FrameBuf *fb, const SparklesRing *ring,
                             const Glyphs *g, const Palette *pal,
                             const char *color, int width) {
    if (width <= 0) {
        return;
    }
    if (!ring || ring->count <= 0) {
        fb_append(fb, pal->dim);
        for (int i = 0; i < width; i++) {
            fb_append(fb, g->spark[0]);
        }
        fb_append(fb, pal->reset);
        return;
    }

    int n     = ring->count < width ? ring->count : width;
    int start = ring->count - n;

    double maxv = 0.0;
    for (int i = 0; i < n; i++) {
        double v = ring_get(ring, start + i);
        if (v > maxv) {
            maxv = v;
        }
    }
    if (maxv <= 0.0) {
        maxv = 1.0;
    }

    int pad = width - n;
    if (pad > 0) {
        fb_append(fb, pal->dim);
        for (int i = 0; i < pad; i++) {
            fb_append(fb, g->spark[0]);
        }
        fb_append(fb, pal->reset);
    }

    fb_append(fb, color);
    for (int i = 0; i < n; i++) {
        double v     = ring_get(ring, start + i);
        int    level = (int)((v / maxv) * 7.0 + 0.5);
        if (level < 0) {
            level = 0;
        }
        if (level > 7) {
            level = 7;
        }
        fb_append(fb, g->spark[level]);
    }
    fb_append(fb, pal->reset);
}

static void render_bar(FrameBuf *fb, int width, double pct,
                       const Glyphs *g, const Palette *pal,
                       const char *fill_color) {
    if (width <= 0) {
        return;
    }
    if (pct < 0.0) {
        pct = 0.0;
    }
    if (pct > 1.0) {
        pct = 1.0;
    }
    int filled = (int)(pct * (double)width + 0.5);
    if (filled > width) {
        filled = width;
    }
    fb_append(fb, fill_color);
    for (int i = 0; i < filled; i++) {
        fb_append(fb, g->bar_full);
    }
    fb_append(fb, pal->reset);
    fb_append(fb, pal->dim);
    for (int i = filled; i < width; i++) {
        fb_append(fb, g->bar_empty);
    }
    fb_append(fb, pal->reset);
}

static const char *pct_color(const Palette *pal, double pct) {
    if (pct >= 0.90) {
        return pal->red;
    }
    if (pct >= 0.70) {
        return pal->yellow;
    }
    return pal->green;
}

/* ========================================================================== */
/* Section 8: Frame rendering context                                          */
/* ========================================================================== */

typedef enum {
    STATUS_LIVE = 0,
    STATUS_RECONNECTING,
    STATUS_WAITING,
    STATUS_PAUSED
} StatusPill;

typedef struct {
    const SparklesSnapshot       *snap;
    const SparklesMetricsTracker *tr;
    const SparklesSysMetrics     *sys;
    const SparklesSession        *sess;
    int                           num_sessions;
    int                           current_idx;

    int  cols;
    bool color;
    bool ascii;

    StatusPill status;
    bool       paused;
    int        interval_ms;
    int        scroll_row;

    bool                  show_help;
    bool                  show_picker;
    int                   picker_sel;
    const SparklesSession *all_sessions;
    int                    all_num_sessions;

    Palette pal;
    Glyphs  glyphs;
} FrameCtx;

static void frame_ctx_init(FrameCtx *ctx) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->current_idx = -1;
    ctx->status      = STATUS_WAITING;
}

/* ========================================================================== */
/* Section 9: Section renderers                                                */
/* ========================================================================== */

static void render_hrule(FrameBuf *fb, const FrameCtx *ctx) {
    fb_append(fb, ctx->pal.dim);
    fb_repeat(fb, ctx->glyphs.box_h, ctx->cols > 2 ? ctx->cols - 2 : 0);
    fb_append(fb, ctx->pal.reset);
    fb_putc(fb, '\n');
}

static void render_header(FrameBuf *fb, const FrameCtx *ctx) {
    const Palette *pal = &ctx->pal;
    const Glyphs  *g   = &ctx->glyphs;
    char           uptime_buf[32];
    char           ctx_buf[32];

    fb_append(fb, pal->bold);
    fb_append(fb, pal->cyan);
    fb_append(fb, g->star);
    fb_append(fb, " sparkles top");
    fb_append(fb, pal->reset);
    fb_append(fb, "  ");

    switch (ctx->status) {
    case STATUS_LIVE:
        fb_append(fb, pal->green);
        fb_append(fb, g->dot_live);
        fb_append(fb, " LIVE");
        break;
    case STATUS_RECONNECTING:
        fb_append(fb, pal->red);
        fb_append(fb, g->dot_rec);
        fb_append(fb, " RECONNECTING");
        break;
    case STATUS_WAITING:
        fb_append(fb, pal->yellow);
        fb_append(fb, g->dot_wait);
        fb_append(fb, " WAITING");
        break;
    case STATUS_PAUSED:
        fb_append(fb, pal->yellow);
        fb_append(fb, g->paused);
        fb_append(fb, " PAUSED");
        break;
    }
    fb_append(fb, pal->reset);

    if (ctx->num_sessions > 1 && ctx->current_idx >= 0) {
        fb_append(fb, pal->dim);
        fb_printf(fb, "  [%d/%d]", ctx->current_idx + 1, ctx->num_sessions);
        fb_append(fb, pal->reset);
    }

    if (ctx->sess) {
        fb_append(fb, pal->dim);
        fb_append(fb, "  ");
        fb_append_sanitized(fb, ctx->sess->host);
        fb_printf(fb, ":%d", ctx->sess->port);
        if (ctx->sess->pid > 0) {
            fb_printf(fb, "  pid:%d", ctx->sess->pid);
        }
        fb_append(fb, pal->reset);

        if (ctx->snap && ctx->snap->ok && ctx->snap->uptime_sec > 0) {
            fmt_uptime(uptime_buf, sizeof(uptime_buf), ctx->snap->uptime_sec);
            fb_append(fb, pal->dim);
            fb_printf(fb, "  up:%s", uptime_buf);
            fb_append(fb, pal->reset);
        }

        if (ctx->snap && ctx->snap->ok && ctx->snap->http_latency_ms > 0.0) {
            fb_append(fb, pal->dim);
            fb_printf(fb, "  %.1fms", ctx->snap->http_latency_ms);
            fb_append(fb, pal->reset);
        }
    }
    fb_putc(fb, '\n');

    if (ctx->snap && ctx->snap->ok) {
        const SparklesSnapshot *snap = ctx->snap;

        if (snap->model[0]) {
            fb_append(fb, pal->white);
            fb_append_sanitized(fb, snap->model);
            fb_append(fb, pal->reset);
        }
        if (snap->model_arch[0]) {
            fb_append(fb, pal->dim);
            fb_append(fb, "  ");
            fb_append_sanitized(fb, snap->model_arch);
            fb_append(fb, pal->reset);
        }
        if (snap->max_batch > 0) {
            fb_append(fb, pal->dim);
            fb_printf(fb, "  batch:%d", snap->max_batch);
            fb_append(fb, pal->reset);
        }
        if (snap->max_ctx > 0) {
            fmt_tokens(ctx_buf, sizeof(ctx_buf), snap->max_ctx);
            fb_append(fb, pal->dim);
            fb_printf(fb, "  ctx:%s", ctx_buf);
            fb_append(fb, pal->reset);
        }

        for (int i = 0; i < snap->num_badges && i < SPARKLES_MAX_BADGES; i++) {
            if (snap->badges[i][0]) {
                fb_append(fb, pal->cyan);
                fb_append(fb, " [");
                fb_append_sanitized(fb, snap->badges[i]);
                fb_append(fb, "]");
                fb_append(fb, pal->reset);
            }
        }
    } else if (ctx->sess) {
        fb_append(fb, pal->dim);
        fb_append(fb, "Connecting to ");
        fb_append_sanitized(fb, ctx->sess->host);
        fb_printf(fb, ":%d...", ctx->sess->port);
        fb_append(fb, pal->reset);
    } else {
        fb_append(fb, pal->dim);
        fb_append(fb, "No session attached");
        fb_append(fb, pal->reset);
    }
    fb_putc(fb, '\n');

    render_hrule(fb, ctx);
}

/* Render the throughput section into a LineList (one entry per line). */
static void render_throughput_col(LineList *out, const FrameCtx *ctx,
                                  int col_width) {
    FrameBuf       fb;
    const Palette *pal = &ctx->pal;
    const Glyphs  *g   = &ctx->glyphs;
    char           buf[64];
    char           buf2[64];

    fb_init(&fb);

    fb_append(&fb, pal->bold);
    fb_append(&fb, pal->cyan);
    fb_append(&fb, "Throughput");
    fb_append(&fb, pal->reset);
    fb_putc(&fb, '\n');
    ll_from_fb(out, &fb);
    fb.len = 0;
    if (fb.data) { fb.data[0] = '\0'; }

    if (!ctx->snap || !ctx->snap->ok) {
        fb_append(&fb, pal->dim);
        fb_append(&fb, "  (no data)");
        fb_append(&fb, pal->reset);
        fb_putc(&fb, '\n');
        ll_from_fb(out, &fb);
        fb_free(&fb);
        return;
    }

    const SparklesSnapshot       *snap = ctx->snap;
    const SparklesMetricsTracker *tr   = ctx->tr;

    fb_append(&fb, "  ");
    fb_append(&fb, pal->dim);
    fb_append(&fb, "Decode  ");
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->green);
    fb_printf(&fb, "%8.1f", tr ? tr->decode_tok_s_ema : 0.0);
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->dim);
    fb_append(&fb, " tok/s");
    if (tr && tr->decode_tok_s > 0.0) {
        fb_printf(&fb, " (inst %.1f)", tr->decode_tok_s);
    }
    fb_append(&fb, pal->reset);
    fb_putc(&fb, '\n');
    ll_from_fb(out, &fb);
    fb.len = 0;
    if (fb.data) { fb.data[0] = '\0'; }

    int spark_w = col_width > 24 ? col_width - 24 : 8;
    if (spark_w > 40) { spark_w = 40; }

    fb_append(&fb, "  ");
    fb_append(&fb, pal->dim);
    fb_append(&fb, "  peak ");
    fb_printf(&fb, "%8.1f  ", tr ? tr->peak_decode_tok_s : 0.0);
    fb_append(&fb, pal->reset);
    render_sparkline(&fb, tr ? &tr->hist_decode_tps : NULL,
                     g, pal, pal->green, spark_w);
    fb_putc(&fb, '\n');
    ll_from_fb(out, &fb);
    fb.len = 0;
    if (fb.data) { fb.data[0] = '\0'; }

    fb_append(&fb, "  ");
    fb_append(&fb, pal->dim);
    fb_append(&fb, "Prefill ");
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->bcyan);
    fb_printf(&fb, "%8.1f", tr ? tr->prefill_tok_s_ema : 0.0);
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->dim);
    fb_append(&fb, " tok/s");
    if (tr && tr->prefill_tok_s > 0.0) {
        fb_printf(&fb, " (inst %.1f)", tr->prefill_tok_s);
    }
    fb_append(&fb, pal->reset);
    fb_putc(&fb, '\n');
    ll_from_fb(out, &fb);
    fb.len = 0;
    if (fb.data) { fb.data[0] = '\0'; }

    fb_append(&fb, "  ");
    fb_append(&fb, pal->dim);
    fb_append(&fb, "  peak ");
    fb_printf(&fb, "%8.1f  ", tr ? tr->peak_prefill_tok_s : 0.0);
    fb_append(&fb, pal->reset);
    render_sparkline(&fb, tr ? &tr->hist_prefill_tps : NULL,
                     g, pal, pal->bcyan, spark_w);
    fb_putc(&fb, '\n');
    ll_from_fb(out, &fb);
    fb.len = 0;
    if (fb.data) { fb.data[0] = '\0'; }

    fb_append(&fb, "  ");
    fb_append(&fb, pal->dim);
    fb_append(&fb, "Req ");
    fb_append(&fb, pal->reset);
    fmt_count(buf, sizeof(buf), snap->total_requests);
    fb_append(&fb, buf);
    fb_append(&fb, pal->dim);
    fb_append(&fb, "  Prompt ");
    fb_append(&fb, pal->reset);
    fmt_count(buf, sizeof(buf), snap->total_prefill_tokens);
    fb_append(&fb, buf);
    fb_putc(&fb, '\n');
    ll_from_fb(out, &fb);
    fb.len = 0;
    if (fb.data) { fb.data[0] = '\0'; }

    fb_append(&fb, "  ");
    fb_append(&fb, pal->dim);
    fb_append(&fb, "Decode tok ");
    fb_append(&fb, pal->reset);
    fmt_count(buf, sizeof(buf), snap->total_decode_tokens);
    fb_append(&fb, buf);
    if (tr && tr->req_per_min > 0.0) {
        fb_append(&fb, pal->dim);
        fb_printf(&fb, "  Req/min %.1f", tr->req_per_min);
        fb_append(&fb, pal->reset);
    }
    fb_putc(&fb, '\n');
    ll_from_fb(out, &fb);
    fb.len = 0;
    if (fb.data) { fb.data[0] = '\0'; }

    if (snap->mixed_piggyback_waves > 0 ||
        snap->mixed_piggyback_decode_tokens > 0) {
        fb_append(&fb, "  ");
        fb_append(&fb, pal->dim);
        fb_append(&fb, "Piggyback ");
        fb_append(&fb, pal->reset);
        fmt_count(buf, sizeof(buf), snap->mixed_piggyback_waves);
        fb_append(&fb, buf);
        fb_append(&fb, pal->dim);
        fb_append(&fb, " waves / ");
        fb_append(&fb, pal->reset);
        fmt_count(buf2, sizeof(buf2), snap->mixed_piggyback_decode_tokens);
        fb_append(&fb, buf2);
        fb_append(&fb, pal->dim);
        fb_append(&fb, " tok");
        fb_append(&fb, pal->reset);
        fb_putc(&fb, '\n');
        ll_from_fb(out, &fb);
        fb.len = 0;
        if (fb.data) { fb.data[0] = '\0'; }
    }

    fb_free(&fb);
}

/* Render the slots & KV section into a LineList. */
static void render_slots_kv_col(LineList *out, const FrameCtx *ctx,
                                int col_width) {
    FrameBuf       fb;
    const Palette *pal = &ctx->pal;
    const Glyphs  *g   = &ctx->glyphs;
    char           buf[64];
    char           buf2[64];

    fb_init(&fb);

    fb_append(&fb, pal->bold);
    fb_append(&fb, pal->cyan);
    fb_append(&fb, "Slots & KV");
    fb_append(&fb, pal->reset);
    fb_putc(&fb, '\n');
    ll_from_fb(out, &fb);
    fb.len = 0;
    if (fb.data) { fb.data[0] = '\0'; }

    if (!ctx->snap || !ctx->snap->ok) {
        fb_append(&fb, pal->dim);
        fb_append(&fb, "  (no data)");
        fb_append(&fb, pal->reset);
        fb_putc(&fb, '\n');
        ll_from_fb(out, &fb);
        fb_free(&fb);
        return;
    }

    const SparklesSnapshot *snap = ctx->snap;

    int max_batch  = snap->max_batch > 0 ? snap->max_batch : 1;
    int decoding   = snap->decoding_slots;
    int prefilling = snap->prefilling_slots;
    int warm       = snap->idle_warm_slots;

    int bar_slots = max_batch;
    if (bar_slots > 32) { bar_slots = 32; }

    int d_show = max_batch > bar_slots ? (decoding * bar_slots) / max_batch : decoding;
    int p_show = max_batch > bar_slots ? (prefilling * bar_slots) / max_batch : prefilling;
    int w_show = max_batch > bar_slots ? (warm * bar_slots) / max_batch : warm;
    int f_show = bar_slots - d_show - p_show - w_show;
    if (f_show < 0) { f_show = 0; }

    fb_append(&fb, "  ");
    fb_append(&fb, pal->dim);
    fb_append(&fb, "Slots ");
    fb_append(&fb, pal->reset);
    fb_append(&fb, "[");
    fb_append(&fb, pal->green);
    for (int i = 0; i < d_show; i++) { fb_append(&fb, "D"); }
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->bcyan);
    for (int i = 0; i < p_show; i++) { fb_append(&fb, "P"); }
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->yellow);
    for (int i = 0; i < w_show; i++) { fb_append(&fb, "W"); }
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->dim);
    for (int i = 0; i < f_show; i++) { fb_append(&fb, "."); }
    fb_append(&fb, pal->reset);
    fb_append(&fb, "]");
    fb_append(&fb, pal->dim);
    fb_printf(&fb, " %d/%d", snap->active_slots, max_batch);
    fb_append(&fb, pal->reset);
    fb_putc(&fb, '\n');
    ll_from_fb(out, &fb);
    fb.len = 0;
    if (fb.data) { fb.data[0] = '\0'; }

    fb_append(&fb, "  ");
    fb_append(&fb, pal->dim);
    fb_append(&fb, "Queue ");
    fb_append(&fb, pal->reset);
    if (snap->waiting_requests > 0) { fb_append(&fb, pal->yellow); }
    fb_printf(&fb, "%d", snap->waiting_requests);
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->dim);
    fb_printf(&fb, "/%d waiting", snap->max_queue > 0 ? snap->max_queue : 0);
    fb_append(&fb, pal->reset);
    fb_putc(&fb, '\n');
    ll_from_fb(out, &fb);
    fb.len = 0;
    if (fb.data) { fb.data[0] = '\0'; }

    if (snap->kv_pages_total > 0) {
        double kv_pct = (double)snap->kv_pages_used /
                        (double)snap->kv_pages_total;
        int    bar_w  = col_width > 30 ? col_width - 30 : 10;
        if (bar_w > 24) { bar_w = 24; }
        if (bar_w < 4)  { bar_w = 4; }

        fb_append(&fb, "  ");
        fb_append(&fb, pal->dim);
        fb_append(&fb, "KV ");
        fb_append(&fb, pal->reset);
        render_bar(&fb, bar_w, kv_pct, g, pal, pct_color(pal, kv_pct));
        fb_append(&fb, " ");
        fb_append(&fb, pct_color(pal, kv_pct));
        fb_printf(&fb, "%5.1f%%", kv_pct * 100.0);
        fb_append(&fb, pal->reset);
        fb_append(&fb, pal->dim);
        fb_printf(&fb, " %d/%d pg", snap->kv_pages_used, snap->kv_pages_total);
        fb_append(&fb, pal->reset);
        fb_putc(&fb, '\n');
        ll_from_fb(out, &fb);
        fb.len = 0;
        if (fb.data) { fb.data[0] = '\0'; }

        if (snap->kv_page_tokens > 0) {
            int64_t used_tok  = (int64_t)snap->kv_pages_used * snap->kv_page_tokens;
            int64_t total_tok = (int64_t)snap->kv_pages_total * snap->kv_page_tokens;
            fmt_tokens(buf, sizeof(buf), used_tok);
            fmt_tokens(buf2, sizeof(buf2), total_tok);
            fb_append(&fb, "  ");
            fb_append(&fb, pal->dim);
            fb_printf(&fb, "   tokens %s/%s", buf, buf2);
            fb_append(&fb, pal->reset);
            fb_putc(&fb, '\n');
            ll_from_fb(out, &fb);
            fb.len = 0;
            if (fb.data) { fb.data[0] = '\0'; }
        }
    }

    fb_append(&fb, "  ");
    fb_append(&fb, pal->dim);
    fb_append(&fb, "Prefix ");
    fb_append(&fb, pal->reset);
    fb_printf(&fb, "%d/%d ckpt",
              snap->protected_prefix_checkpoints, snap->prefix_checkpoints);
    if (snap->prefix_cache_hits > 0 || snap->visible_cache_hits > 0 ||
        snap->slot_affinity_hits > 0 || snap->prefix_coalesce_hits > 0) {
        fb_append(&fb, pal->dim);
        fb_append(&fb, "  hits ");
        fb_append(&fb, pal->reset);
        fmt_count(buf, sizeof(buf), snap->prefix_cache_hits);
        fb_append(&fb, buf);
        fb_append(&fb, pal->dim);
        fb_append(&fb, "/");
        fb_append(&fb, pal->reset);
        fmt_count(buf, sizeof(buf), snap->visible_cache_hits);
        fb_append(&fb, buf);
        fb_append(&fb, pal->dim);
        fb_append(&fb, "/");
        fb_append(&fb, pal->reset);
        fmt_count(buf, sizeof(buf), snap->slot_affinity_hits);
        fb_append(&fb, buf);
        fb_append(&fb, pal->dim);
        fb_append(&fb, "/");
        fb_append(&fb, pal->reset);
        fmt_count(buf, sizeof(buf), snap->prefix_coalesce_hits);
        fb_append(&fb, buf);
    }
    fb_putc(&fb, '\n');
    ll_from_fb(out, &fb);
    fb.len = 0;
    if (fb.data) { fb.data[0] = '\0'; }

    if (snap->total_cached_tokens > 0) {
        fb_append(&fb, "  ");
        fb_append(&fb, pal->dim);
        fb_append(&fb, "  cached ");
        fb_append(&fb, pal->reset);
        fmt_count(buf, sizeof(buf), snap->total_cached_tokens);
        fb_append(&fb, buf);
        fb_append(&fb, pal->dim);
        fb_append(&fb, " tok");
        fb_append(&fb, pal->reset);
        fb_putc(&fb, '\n');
        ll_from_fb(out, &fb);
        fb.len = 0;
        if (fb.data) { fb.data[0] = '\0'; }
    }

    if (snap->kv_disk_enabled) {
        fb_append(&fb, "  ");
        fb_append(&fb, pal->dim);
        fb_append(&fb, "DiskKV ");
        fb_append(&fb, pal->reset);
        fb_printf(&fb, "%d entries", snap->kv_disk_entries);
        fb_append(&fb, pal->dim);
        fb_printf(&fb, "  %.1f MB", snap->kv_disk_used_mb);
        fb_append(&fb, pal->reset);
        if (snap->kv_disk_hits > 0 || snap->kv_disk_spills > 0) {
            fb_append(&fb, pal->dim);
            fb_append(&fb, "  ");
            fb_append(&fb, pal->reset);
            fmt_count(buf, sizeof(buf), snap->kv_disk_hits);
            fb_append(&fb, buf);
            fb_append(&fb, pal->dim);
            fb_append(&fb, " hits / ");
            fb_append(&fb, pal->reset);
            fmt_count(buf, sizeof(buf), snap->kv_disk_spills);
            fb_append(&fb, buf);
            fb_append(&fb, pal->dim);
            fb_append(&fb, " spills");
            fb_append(&fb, pal->reset);
        }
        fb_putc(&fb, '\n');
        ll_from_fb(out, &fb);
        fb.len = 0;
        if (fb.data) { fb.data[0] = '\0'; }
    }

    if (snap->spec_dflash2_steps > 0 || snap->spec_batch_mtp_steps > 0 ||
        snap->spec_drafted_tokens > 0) {
        fb_append(&fb, "  ");
        fb_append(&fb, pal->dim);
        fb_append(&fb, "Spec ");
        fb_append(&fb, pal->reset);

        if (snap->spec_drafted_tokens > 0) {
            double accept_pct =
                100.0 * (double)snap->spec_accepted_tokens /
                (double)snap->spec_drafted_tokens;
            uint64_t total_steps = snap->spec_dflash2_steps +
                                   snap->spec_batch_mtp_steps;
            double avg_per_step = total_steps > 0
                                      ? (double)snap->spec_accepted_tokens /
                                        (double)total_steps
                                      : 0.0;
            fb_append(&fb, pal->green);
            fb_printf(&fb, "%.0f%% accept", accept_pct);
            fb_append(&fb, pal->reset);
            fb_append(&fb, pal->dim);
            fb_printf(&fb, "  %.2f tok/step", avg_per_step);
            fb_append(&fb, pal->reset);
        }
        if (snap->spec_dflash2_steps > 0) {
            fb_append(&fb, pal->dim);
            fb_append(&fb, "  DFlash2 ");
            fb_append(&fb, pal->reset);
            fmt_count(buf, sizeof(buf), snap->spec_dflash2_steps);
            fb_append(&fb, buf);
        }
        if (snap->spec_batch_mtp_steps > 0) {
            fb_append(&fb, pal->dim);
            fb_append(&fb, "  MTP ");
            fb_append(&fb, pal->reset);
            fmt_count(buf, sizeof(buf), snap->spec_batch_mtp_steps);
            fb_append(&fb, buf);
        }
        fb_putc(&fb, '\n');
        ll_from_fb(out, &fb);
        fb.len = 0;
        if (fb.data) { fb.data[0] = '\0'; }
    }

    if (snap->gpu_allocated_gb > 0.0) {
        fb_append(&fb, "  ");
        fb_append(&fb, pal->dim);
        fb_append(&fb, "GPU alloc ");
        fb_append(&fb, pal->reset);
        fb_printf(&fb, "%.1f GB", snap->gpu_allocated_gb);
        fb_putc(&fb, '\n');
        ll_from_fb(out, &fb);
        fb.len = 0;
        if (fb.data) { fb.data[0] = '\0'; }
    }

    fb_free(&fb);
}

/* Merge two columns side by side into the output FrameBuf. */
static void merge_columns(FrameBuf *fb, const LineList *left,
                          const LineList *right, int left_w,
                          const FrameCtx *ctx) {
    int n = left->count > right->count ? left->count : right->count;
    for (int i = 0; i < n; i++) {
        const char *ll = i < left->count  ? left->lines[i]  : "";
        const char *rl = i < right->count ? right->lines[i] : "";
        int         lw = i < left->count  ? left->widths[i] : 0;

        fb_append(fb, ll);
        int pad = left_w - lw;
        if (pad > 0) {
            for (int j = 0; j < pad; j++) { fb_putc(fb, ' '); }
        }
        fb_append(fb, ctx->pal.dim);
        fb_append(fb, "  ");
        fb_append(fb, ctx->glyphs.box_v);
        fb_append(fb, "  ");
        fb_append(fb, ctx->pal.reset);
        fb_append(fb, rl);
        fb_putc(fb, '\n');
    }
}

static void render_throughput_section(FrameBuf *fb, const FrameCtx *ctx) {
    bool two_col = ctx->cols >= 104;

    if (two_col) {
        int left_w = (ctx->cols - 4) / 2;
        if (left_w < 40) { left_w = 40; }
        int right_w = ctx->cols - left_w - 4;

        LineList left, right;
        ll_init(&left);
        ll_init(&right);
        render_throughput_col(&left, ctx, left_w);
        render_slots_kv_col(&right, ctx, right_w);
        merge_columns(fb, &left, &right, left_w, ctx);
        ll_free(&left);
        ll_free(&right);
    } else {
        LineList col;
        ll_init(&col);
        render_throughput_col(&col, ctx, ctx->cols);
        for (int i = 0; i < col.count; i++) {
            fb_append(fb, col.lines[i]);
            fb_putc(fb, '\n');
        }
        ll_free(&col);

        ll_init(&col);
        render_slots_kv_col(&col, ctx, ctx->cols);
        for (int i = 0; i < col.count; i++) {
            fb_append(fb, col.lines[i]);
            fb_putc(fb, '\n');
        }
        ll_free(&col);
    }
}

/* Render the host & GPU hardware strip (1 line). */
static void render_host_strip(FrameBuf *fb, const FrameCtx *ctx) {
    const Palette           *pal = &ctx->pal;
    const Glyphs            *g   = &ctx->glyphs;
    const SparklesSysMetrics *sys = ctx->sys;

    if (!sys) { return; }

    bool wrote = false;

    if (sys->mem_valid && sys->mem_total_gb > 0.0) {
        double pct = sys->mem_used_gb / sys->mem_total_gb;
        fb_append(fb, pal->dim);
        fb_append(fb, "Host ");
        fb_append(fb, pal->reset);
        fb_printf(fb, "%.1f/%.1f GB ", sys->mem_used_gb, sys->mem_total_gb);
        render_bar(fb, 10, pct, g, pal, pct_color(pal, pct));
        wrote = true;
    }

    if (sys->gpu_valid) {
        if (wrote) {
            fb_append(fb, pal->dim);
            fb_append(fb, "  ");
            fb_append(fb, pal->reset);
        }
        fb_append(fb, pal->dim);
        fb_append(fb, "GPU ");
        fb_append(fb, pal->reset);
        if (sys->gpu_name[0]) {
            fb_append(fb, pal->white);
            fb_append_sanitized(fb, sys->gpu_name);
            fb_append(fb, pal->reset);
        }
        if (sys->gpu_util_pct >= 0) {
            const char *util_col = pal->green;
            if (sys->gpu_util_pct >= 90) {
                util_col = pal->red;
            } else if (sys->gpu_util_pct >= 70) {
                util_col = pal->yellow;
            }
            fb_append(fb, " ");
            fb_append(fb, util_col);
            fb_printf(fb, "%3d%%", sys->gpu_util_pct);
            fb_append(fb, pal->reset);
        }
        fb_append(fb, pal->dim);
        if (sys->gpu_temp_c >= 0) {
            fb_printf(fb, ctx->ascii ? "  %dC" : "  %d\xc2\xb0" "C",
                      sys->gpu_temp_c);
        }
        if (sys->gpu_power_w >= 0.0) {
            fb_printf(fb, "  %.0fW", sys->gpu_power_w);
        }
        if (sys->gpu_clock_mhz >= 0) {
            fb_printf(fb, "  %dMHz", sys->gpu_clock_mhz);
        }
        fb_append(fb, pal->reset);
        wrote = true;
    }

    if (ctx->snap && ctx->snap->ok && ctx->snap->gpu_allocated_gb > 0.0) {
        if (wrote) {
            fb_append(fb, pal->dim);
            fb_append(fb, "  ");
            fb_append(fb, pal->reset);
        }
        fb_append(fb, pal->dim);
        fb_append(fb, "SrvGPU ");
        fb_append(fb, pal->reset);
        fb_printf(fb, "%.1f GB", ctx->snap->gpu_allocated_gb);
        wrote = true;
    }

    if (wrote) {
        fb_putc(fb, '\n');
        render_hrule(fb, ctx);
    }
}

/* Render the live active slots table. */
static void render_slots_table(FrameBuf *fb, const FrameCtx *ctx) {
    const Palette           *pal  = &ctx->pal;
    const SparklesSnapshot *snap = ctx->snap;

    if (!snap || !snap->ok) { return; }

    fb_putc(fb, '\n');

    if (!snap->has_stats_endpoint) {
        fb_append(fb, pal->dim);
        fb_append(fb, "Connected via /health (upgrade server for per-slot /stats live view)");
        fb_append(fb, pal->reset);
        fb_putc(fb, '\n');
        return;
    }

    if (snap->num_slots == 0) {
        fb_append(fb, pal->dim);
        fb_append(fb, ctx->ascii
                          ? "No active requests (server idle - waiting for traffic)"
                          : "No active requests (server idle — waiting for traffic)");
        fb_append(fb, pal->reset);
        fb_putc(fb, '\n');
        return;
    }

    fb_append(fb, pal->bold);
    fb_append(fb, pal->dim);
    fb_append(fb, " SLOT  STATE    REQ_ID      PROMPT   CACHED   GEN/MAX     KV_PG   TTFT     TOK/S    ELAPSED");
    fb_append(fb, pal->reset);
    fb_putc(fb, '\n');

    int total = snap->num_slots;
    int rows = detect_term_rows();
    int max_display = rows > 0 ? rows - 16 : 10;
    if (max_display < 3) { max_display = 3; }

    int max_scroll = total > max_display ? total - max_display : 0;
    int start = ctx->scroll_row;
    if (start < 0) { start = 0; }
    if (start > max_scroll) { start = max_scroll; }

    if (max_display > total - start) { max_display = total - start; }

    for (int i = 0; i < max_display; i++) {
        int idx = start + i;
        if (idx >= total || idx >= SPARKLES_MAX_SLOTS) { break; }
        const SparklesSlotInfo *slot = &snap->slots[idx];
        char                    elapsed_buf[32];
        char                    ttft_buf[32];
        char                    prompt_buf[32];
        char                    gen_buf[32];

        fb_printf(fb, " %4d  ", slot->slot_id);

        switch (slot->state) {
        case SLOT_DECODE:
            fb_append(fb, pal->green);
            fb_append(fb, "DECODE ");
            break;
        case SLOT_PREFILL:
            fb_append(fb, pal->bcyan);
            fb_append(fb, "PREFILL");
            break;
        case SLOT_WARM:
            fb_append(fb, pal->yellow);
            fb_append(fb, "WARM   ");
            break;
        default:
            fb_append(fb, pal->dim);
            fb_append(fb, "FREE   ");
            break;
        }
        fb_append(fb, pal->reset);

        if (slot->request_id > 0) {
            fb_printf(fb, "  %8llu", (unsigned long long)slot->request_id);
        } else {
            fb_append(fb, "         -");
        }

        if (slot->state == SLOT_PREFILL && slot->prompt_tokens > 0) {
            snprintf(prompt_buf, sizeof(prompt_buf), "%d/%d",
                     slot->prefill_done, slot->prompt_tokens);
        } else {
            snprintf(prompt_buf, sizeof(prompt_buf), "%d", slot->prompt_tokens);
        }
        fb_printf(fb, "  %10s", prompt_buf);
        fb_printf(fb, "  %7d", slot->cached_tokens);

        snprintf(gen_buf, sizeof(gen_buf), "%d/%d",
                 slot->generated_tokens, slot->max_tokens);
        fb_printf(fb, "  %9s", gen_buf);
        fb_printf(fb, "  %6d", slot->kv_pages);

        if (slot->ttft_ms > 0.0) {
            snprintf(ttft_buf, sizeof(ttft_buf), "%.0fms", slot->ttft_ms);
            fb_printf(fb, "  %7s", ttft_buf);
        } else {
            fb_append(fb, "       -");
        }

        if (slot->decode_tok_s > 0.0) {
            fb_append(fb, pal->green);
            fb_printf(fb, "  %7.1f", slot->decode_tok_s);
            fb_append(fb, pal->reset);
        } else {
            fb_append(fb, pal->dim);
            fb_append(fb, "      -");
            fb_append(fb, pal->reset);
        }

        fmt_elapsed(elapsed_buf, sizeof(elapsed_buf), slot->elapsed_ms);
        fb_printf(fb, "  %8s", elapsed_buf);
        fb_putc(fb, '\n');
    }

    int remaining = total - start - max_display;
    if (remaining > 0) {
        fb_append(fb, pal->dim);
        fb_printf(fb, "  ... %d more (j/k to scroll)", remaining);
        fb_append(fb, pal->reset);
        fb_putc(fb, '\n');
    }
}

static void render_footer(FrameBuf *fb, const FrameCtx *ctx) {
    const Palette *pal = &ctx->pal;

    render_hrule(fb, ctx);

    fb_append(fb, pal->dim);
    fb_append(fb, " [q] Quit");
    if (ctx->num_sessions > 1) {
        fb_printf(fb, "  [s/Tab] Sessions (%d)", ctx->num_sessions);
    } else {
        fb_append(fb, "  [s/Tab] Sessions");
    }
    fb_append(fb, "  [p/Space] Pause");
    fb_printf(fb, "  [+/-] Rate (%dms)", ctx->interval_ms);
    fb_append(fb, "  [j/k] Scroll");
    fb_append(fb, "  [r] Refresh");
    fb_append(fb, "  [?] Help");
    fb_append(fb, pal->reset);
    fb_putc(fb, '\n');
}

static void render_waiting_screen(FrameBuf *fb, const FrameCtx *ctx) {
    const Palette *pal = &ctx->pal;
    const Glyphs  *g   = &ctx->glyphs;

    fb_putc(fb, '\n');
    fb_putc(fb, '\n');

    int pad = (ctx->cols - 50) / 2;
    if (pad < 0) { pad = 0; }

    for (int i = 0; i < pad; i++) { fb_putc(fb, ' '); }
    fb_append(fb, pal->yellow);
    fb_append(fb, g->dot_wait);
    fb_append(fb, pal->reset);
    fb_append(fb, pal->bold);
    fb_append(fb, " Waiting for a running sparkles serve session...");
    fb_append(fb, pal->reset);
    fb_putc(fb, '\n');

    for (int i = 0; i < pad; i++) { fb_putc(fb, ' '); }
    fb_append(fb, pal->dim);
    fb_append(fb, "Start one with: ");
    fb_append(fb, pal->reset);
    fb_append(fb, pal->cyan);
    fb_append(fb, "sparkles serve --model <path>");
    fb_append(fb, pal->reset);
    fb_putc(fb, '\n');

    fb_putc(fb, '\n');

    for (int i = 0; i < pad; i++) { fb_putc(fb, ' '); }
    fb_append(fb, pal->dim);
    fb_append(fb, "Re-scanning every 1s — auto-attach when a session appears.");
    fb_append(fb, pal->reset);
    fb_putc(fb, '\n');

    fb_putc(fb, '\n');
    render_footer(fb, ctx);
}

/* ========================================================================== */
/* Section 10: Overlay renderers                                               */
/* ========================================================================== */

static void render_picker_overlay(FrameBuf *fb, const FrameCtx *ctx) {
    const Palette *pal = &ctx->pal;
    const Glyphs  *g   = &ctx->glyphs;

    fb_append(fb, pal->bold);
    fb_append(fb, pal->cyan);
    fb_append(fb, "Session Picker");
    fb_append(fb, pal->reset);
    fb_append(fb, pal->dim);
    fb_append(fb, "  (j/k navigate, Enter attach, Esc close)");
    fb_append(fb, pal->reset);
    fb_putc(fb, '\n');
    render_hrule(fb, ctx);

    fb_append(fb, pal->bold);
    fb_append(fb, pal->dim);
    fb_append(fb, "   PID     ENDPOINT            MODEL                 SLOTS   KV%    STATUS");
    fb_append(fb, pal->reset);
    fb_putc(fb, '\n');

    int n = ctx->all_num_sessions;
    if (n > SPARKLES_MAX_SESSIONS) { n = SPARKLES_MAX_SESSIONS; }

    for (int i = 0; i < n; i++) {
        const SparklesSession *s   = &ctx->all_sessions[i];
        bool                   sel = (i == ctx->picker_sel);
        char                   kv_buf[16];
        char                   slots_buf[16];
        char                   host_san[128];
        char                   model_san[256];
        char                   model_trunc[24];

        if (sel) { fb_append(fb, pal->bg_cyan); }

        sanitize_copy(host_san, sizeof(host_san), s->host);
        sanitize_copy(model_san, sizeof(model_san), s->model);

        fb_append(fb, sel ? " > " : "   ");
        fb_printf(fb, "%7d", s->pid);
        fb_printf(fb, "  %-20s", host_san);
        fb_printf(fb, ":%-5d", s->port);

        snprintf(model_trunc, sizeof(model_trunc), "%.20s", model_san);
        fb_printf(fb, "  %-20s", model_trunc);

        snprintf(slots_buf, sizeof(slots_buf), "%d/%d",
                 s->active_slots, s->max_batch);
        fb_printf(fb, "  %6s", slots_buf);

        if (s->kv_pages_total > 0) {
            snprintf(kv_buf, sizeof(kv_buf), "%.0f%%",
                     100.0 * (double)s->kv_pages_used /
                     (double)s->kv_pages_total);
        } else {
            snprintf(kv_buf, sizeof(kv_buf), "-");
        }
        fb_printf(fb, "  %5s", kv_buf);

        if (s->reachable) {
            fb_append(fb, pal->green);
            fb_printf(fb, "  %s LIVE", g->dot_live);
        } else if (s->alive) {
            fb_append(fb, pal->yellow);
            fb_printf(fb, "  %s starting", g->dot_wait);
        } else {
            fb_append(fb, pal->red);
            fb_append(fb, "  dead");
        }
        fb_append(fb, pal->reset);
        fb_putc(fb, '\n');
    }

    if (n == 0) {
        fb_append(fb, pal->dim);
        fb_append(fb, "  No sessions discovered.");
        fb_append(fb, pal->reset);
        fb_putc(fb, '\n');
    }

    render_hrule(fb, ctx);
    fb_append(fb, pal->dim);
    fb_append(fb, " [Enter] Attach  [j/k] Navigate  [Esc/s] Close");
    fb_append(fb, pal->reset);
    fb_putc(fb, '\n');
}

static void render_help_overlay(FrameBuf *fb, const FrameCtx *ctx) {
    const Palette *pal = &ctx->pal;

    fb_append(fb, pal->bold);
    fb_append(fb, pal->cyan);
    fb_append(fb, "Help — sparkles top");
    fb_append(fb, pal->reset);
    fb_putc(fb, '\n');
    render_hrule(fb, ctx);

    static const char *rows[][2] = {
        { "q, Ctrl-C",  "Quit" },
        { "p, Space",   "Pause / resume live polling" },
        { "r",          "Force immediate re-scan + poll" },
        { "s",          "Toggle session picker overlay" },
        { "Tab",        "Cycle to next discovered session" },
        { "+, =",       "Faster refresh (min 50ms)" },
        { "-, _",       "Slower refresh (max 5000ms)" },
        { "j, Down",    "Scroll slot table / picker down" },
        { "k, Up",      "Scroll slot table / picker up" },
        { "?, h",       "Toggle this help overlay" },
        { "Esc",        "Close active overlay" },
    };

    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
        fb_append(fb, "  ");
        fb_append(fb, pal->cyan);
        fb_printf(fb, "%-12s", rows[i][0]);
        fb_append(fb, pal->reset);
        fb_append(fb, pal->dim);
        fb_append(fb, rows[i][1]);
        fb_append(fb, pal->reset);
        fb_putc(fb, '\n');
    }

    fb_putc(fb, '\n');
    fb_append(fb, pal->dim);
    fb_append(fb, " Status pills: ");
    fb_append(fb, pal->reset);
    fb_append(fb, pal->green);
    fb_append(fb, ctx->glyphs.dot_live);
    fb_append(fb, " LIVE");
    fb_append(fb, pal->reset);
    fb_append(fb, pal->dim);
    fb_append(fb, " (connected), ");
    fb_append(fb, pal->reset);
    fb_append(fb, pal->red);
    fb_append(fb, ctx->glyphs.dot_rec);
    fb_append(fb, " RECONNECTING");
    fb_append(fb, pal->reset);
    fb_append(fb, pal->dim);
    fb_append(fb, " (lost connection), ");
    fb_append(fb, pal->reset);
    fb_append(fb, pal->yellow);
    fb_append(fb, ctx->glyphs.dot_wait);
    fb_append(fb, " WAITING");
    fb_append(fb, pal->reset);
    fb_append(fb, pal->dim);
    fb_append(fb, " (no session), ");
    fb_append(fb, pal->reset);
    fb_append(fb, pal->yellow);
    fb_append(fb, ctx->glyphs.paused);
    fb_append(fb, " PAUSED");
    fb_append(fb, pal->reset);
    fb_putc(fb, '\n');

    render_hrule(fb, ctx);
    fb_append(fb, pal->dim);
    fb_append(fb, " Press any key to close");
    fb_append(fb, pal->reset);
    fb_putc(fb, '\n');
}

/* ========================================================================== */
/* Section 11: Frame assembly                                                  */
/* ========================================================================== */

static void render_frame_content(FrameBuf *fb, const FrameCtx *ctx) {
    if (ctx->show_help) {
        render_help_overlay(fb, ctx);
        return;
    }
    if (ctx->show_picker) {
        render_picker_overlay(fb, ctx);
        return;
    }

    if (ctx->status == STATUS_WAITING && !ctx->sess) {
        render_header(fb, ctx);
        render_waiting_screen(fb, ctx);
        return;
    }

    render_header(fb, ctx);
    fb_putc(fb, '\n');
    render_throughput_section(fb, ctx);
    fb_putc(fb, '\n');
    render_host_strip(fb, ctx);
    render_slots_table(fb, ctx);
    fb_putc(fb, '\n');
    render_footer(fb, ctx);
}

/* ========================================================================== */
/* Section 12: sparkles_render_snapshot_once (public)                          */
/* ========================================================================== */

void sparkles_render_snapshot_once(FILE *fp, const SparklesSnapshot *snap,
                                   const SparklesMetricsTracker *tr,
                                   const SparklesSysMetrics *sys,
                                   const SparklesSession *sess, int num_sessions,
                                   int cols, bool color, bool ascii) {
    if (!fp) { return; }

    FrameCtx ctx;
    frame_ctx_init(&ctx);
    ctx.snap         = snap;
    ctx.tr           = tr;
    ctx.sys          = sys;
    ctx.sess         = sess;
    ctx.num_sessions = num_sessions;
    ctx.current_idx  = sess ? 0 : -1;
    ctx.cols         = cols > 0 ? cols : 100;
    ctx.color        = color;
    ctx.ascii        = ascii;
    ctx.interval_ms  = 250;
    ctx.status       = STATUS_LIVE;

    if (!snap || !snap->ok) {
        ctx.status = sess ? STATUS_RECONNECTING : STATUS_WAITING;
    }

    palette_init(&ctx.pal, color);
    glyphs_init(&ctx.glyphs, ascii);

    FrameBuf fb;
    fb_init(&fb);
    render_frame_content(&fb, &ctx);

    if (fb.data && fb.len > 0) {
        fwrite(fb.data, 1, fb.len, fp);
    }
    fb_free(&fb);
}

/* ========================================================================== */
/* Section 13: sparkles_print_snapshot_json (public)                           */
/* ========================================================================== */

void sparkles_print_snapshot_json(FILE *fp, const SparklesSnapshot *snap,
                                  const SparklesMetricsTracker *tr,
                                  const SparklesSysMetrics *sys) {
    if (!fp || !snap) { return; }

    fprintf(fp, "{");

    fprintf(fp, "\"ok\":%s,", snap->ok ? "true" : "false");
    fprintf(fp, "\"http_status\":%d,", snap->http_status);
    fprintf(fp, "\"http_latency_ms\":%.2f,", snap->http_latency_ms);
    fprintf(fp, "\"has_stats_endpoint\":%s,",
            snap->has_stats_endpoint ? "true" : "false");

    fprintf(fp, "\"session_id\":");
    json_write_escaped(fp, snap->session_id);
    fprintf(fp, ",\"host\":");
    json_write_escaped(fp, snap->host);
    fprintf(fp, ",\"port\":%d,", snap->port);
    fprintf(fp, "\"pid\":%d,", snap->pid);
    fprintf(fp, "\"uptime_sec\":%lld,", (long long)snap->uptime_sec);
    fprintf(fp, "\"status\":");
    json_write_escaped(fp, snap->status);
    fprintf(fp, ",\"model\":");
    json_write_escaped(fp, snap->model);
    fprintf(fp, ",\"model_arch\":");
    json_write_escaped(fp, snap->model_arch);

    fprintf(fp, ",\"max_batch\":%d,", snap->max_batch);
    fprintf(fp, "\"max_ctx\":%d,", snap->max_ctx);

    fprintf(fp, "\"active_slots\":%d,", snap->active_slots);
    fprintf(fp, "\"decoding_slots\":%d,", snap->decoding_slots);
    fprintf(fp, "\"prefilling_slots\":%d,", snap->prefilling_slots);
    fprintf(fp, "\"idle_warm_slots\":%d,", snap->idle_warm_slots);
    fprintf(fp, "\"waiting_requests\":%d,", snap->waiting_requests);

    fprintf(fp, "\"kv_pages_used\":%d,", snap->kv_pages_used);
    fprintf(fp, "\"kv_pages_total\":%d,", snap->kv_pages_total);
    fprintf(fp, "\"kv_page_tokens\":%d,", snap->kv_page_tokens);
    fprintf(fp, "\"gpu_allocated_gb\":%.2f,", snap->gpu_allocated_gb);

    fprintf(fp, "\"total_requests\":%llu,",
            (unsigned long long)snap->total_requests);
    fprintf(fp, "\"requests_completed_total\":%llu,",
            (unsigned long long)snap->requests_completed_total);
    fprintf(fp, "\"total_prefill_tokens\":%llu,",
            (unsigned long long)snap->total_prefill_tokens);
    fprintf(fp, "\"total_decode_tokens\":%llu,",
            (unsigned long long)snap->total_decode_tokens);

    fprintf(fp, "\"rates\":{");
    fprintf(fp, "\"decode_tok_s\":%.2f,", tr ? tr->decode_tok_s : 0.0);
    fprintf(fp, "\"decode_tok_s_ema\":%.2f,",
            tr ? tr->decode_tok_s_ema : 0.0);
    fprintf(fp, "\"prefill_tok_s\":%.2f,", tr ? tr->prefill_tok_s : 0.0);
    fprintf(fp, "\"prefill_tok_s_ema\":%.2f,",
            tr ? tr->prefill_tok_s_ema : 0.0);
    fprintf(fp, "\"req_per_min\":%.2f,", tr ? tr->req_per_min : 0.0);
    fprintf(fp, "\"peak_decode_tok_s\":%.2f,",
            tr ? tr->peak_decode_tok_s : 0.0);
    fprintf(fp, "\"peak_prefill_tok_s\":%.2f",
            tr ? tr->peak_prefill_tok_s : 0.0);
    fprintf(fp, "},");

    fprintf(fp, "\"system\":{");
    fprintf(fp, "\"mem_total_gb\":%.2f,", sys ? sys->mem_total_gb : 0.0);
    fprintf(fp, "\"mem_used_gb\":%.2f,", sys ? sys->mem_used_gb : 0.0);
    fprintf(fp, "\"gpu_valid\":%s,",
            (sys && sys->gpu_valid) ? "true" : "false");
    if (sys && sys->gpu_valid && sys->gpu_util_pct >= 0) {
        fprintf(fp, "\"gpu_util_pct\":%d,", sys->gpu_util_pct);
    } else {
        fprintf(fp, "\"gpu_util_pct\":null,");
    }
    if (sys && sys->gpu_valid && sys->gpu_temp_c >= 0) {
        fprintf(fp, "\"gpu_temp_c\":%d,", sys->gpu_temp_c);
    } else {
        fprintf(fp, "\"gpu_temp_c\":null,");
    }
    if (sys && sys->gpu_valid && sys->gpu_power_w >= 0.0) {
        fprintf(fp, "\"gpu_power_w\":%.1f,", sys->gpu_power_w);
    } else {
        fprintf(fp, "\"gpu_power_w\":null,");
    }
    if (sys && sys->gpu_valid && sys->gpu_clock_mhz >= 0) {
        fprintf(fp, "\"gpu_clock_mhz\":%d", sys->gpu_clock_mhz);
    } else {
        fprintf(fp, "\"gpu_clock_mhz\":null");
    }
    fprintf(fp, "},");

    fprintf(fp, "\"slots\":[");
    for (int i = 0; i < snap->num_slots && i < SPARKLES_MAX_SLOTS; i++) {
        const SparklesSlotInfo *s = &snap->slots[i];
        if (i > 0) { fprintf(fp, ","); }
        fprintf(fp, "{");
        fprintf(fp, "\"slot_id\":%d,", s->slot_id);
        fprintf(fp, "\"state\":%d,", (int)s->state);
        fprintf(fp, "\"request_id\":%llu,",
                (unsigned long long)s->request_id);
        fprintf(fp, "\"prompt_tokens\":%d,", s->prompt_tokens);
        fprintf(fp, "\"prefill_done\":%d,", s->prefill_done);
        fprintf(fp, "\"cached_tokens\":%d,", s->cached_tokens);
        fprintf(fp, "\"generated_tokens\":%d,", s->generated_tokens);
        fprintf(fp, "\"max_tokens\":%d,", s->max_tokens);
        fprintf(fp, "\"kv_pages\":%d,", s->kv_pages);
        fprintf(fp, "\"elapsed_ms\":%.1f,", s->elapsed_ms);
        fprintf(fp, "\"ttft_ms\":%.1f,", s->ttft_ms);
        fprintf(fp, "\"decode_tok_s\":%.2f", s->decode_tok_s);
        fprintf(fp, "}");
    }
    fprintf(fp, "]}");
}

/* ========================================================================== */
/* Section 14: Interactive loop helpers                                        */
/* ========================================================================== */

static struct termios g_orig_termios;
static bool           g_termios_saved = false;
static bool           g_alt_screen    = false;

static void restore_terminal(void) {
    if (g_alt_screen) {
        if (write_all(STDOUT_FILENO, "\x1b[?25h\x1b[?1049l", 14) == 0) {
            g_alt_screen = false;
        }
    }
    if (g_termios_saved) {
        tcsetattr(STDIN_FILENO, TCSANOW, &g_orig_termios);
        g_termios_saved = false;
    }
}

static void cleanup_at_exit(void) {
    restore_terminal();
}

static bool enter_raw_mode(void) {
    if (tcgetattr(STDIN_FILENO, &g_orig_termios) != 0) {
        return false;
    }
    g_termios_saved = true;

    struct termios raw = g_orig_termios;
    raw.c_iflag &= (tcflag_t)~(BRKINT | ICRNL | INPCK | ISTRIP | IXON);
    raw.c_oflag &= (tcflag_t)~(OPOST);
    raw.c_cflag |= (CS8);
    raw.c_lflag &= (tcflag_t)~(ECHO | ICANON | IEXTEN | ISIG);
    raw.c_cc[VMIN]  = 0;
    raw.c_cc[VTIME] = 0;

    if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) != 0) {
        g_termios_saved = false;
        return false;
    }
    return true;
}

static void sleep_interruptible(int ms) {
    uint64_t deadline = sparkles_mono_ms() + (uint64_t)ms;
    while (!g_sigint && !g_sigterm) {
        uint64_t now = sparkles_mono_ms();
        if (now >= deadline) { break; }
        uint64_t remaining = deadline - now;
        int      chunk     = remaining > 50 ? 50 : (int)remaining;
        struct timespec ts = { chunk / 1000,
                               (long)(chunk % 1000) * 1000000L };
        nanosleep(&ts, NULL);
    }
}

static int find_session_idx(const SparklesSession *sessions, int n,
                            const char *session_id) {
    for (int i = 0; i < n; i++) {
        if (strcmp(sessions[i].session_id, session_id) == 0) {
            return i;
        }
    }
    return -1;
}

/* ========================================================================== */
/* Section 15: Non-interactive modes                                           */
/* ========================================================================== */

static int resolve_target_session(const SparklesTopConfig *cfg,
                                  SparklesSession *out) {
    if (cfg->attach_target) {
        char err[256];
        if (sparkles_resolve_target(cfg->attach_target, out, err,
                                    sizeof(err)) != 0) {
            fprintf(stderr, "sparkles: %s\n", err);
            return -1;
        }
        return 0;
    }

    SparklesSession sessions[SPARKLES_MAX_SESSIONS];
    int n = sparkles_discover_sessions(sessions, SPARKLES_MAX_SESSIONS,
                                       true, 500);
    if (n <= 0) {
        fprintf(stderr,
                "sparkles: no running sessions found (start one with: "
                "sparkles serve --model <path>)\n");
        return -1;
    }

    int pick = 0;
    for (int i = 0; i < n; i++) {
        if (sessions[i].reachable) {
            pick = i;
            break;
        }
    }
    *out = sessions[pick];
    return 0;
}

static int run_non_interactive(const SparklesTopConfig *cfg) {
    SparklesSession sess;
    memset(&sess, 0, sizeof(sess));

    if (resolve_target_session(cfg, &sess) != 0) {
        return 1;
    }

    if (cfg->json_mode) {
        SparklesSnapshot snap;
        memset(&snap, 0, sizeof(snap));
        if (sparkles_fetch_snapshot(sess.host, sess.port, 3000, &snap) != 0) {
            fprintf(stderr, "sparkles: fetch failed: %s\n", snap.err);
            return 1;
        }
        SparklesMetricsTracker tr;
        metrics_init(&tr);
        metrics_update(&tr, &snap);
        SparklesSysMetrics sys;
        memset(&sys, 0, sizeof(sys));
        sample_sys_metrics(&sys, sparkles_mono_ms());
        sparkles_print_snapshot_json(stdout, &snap, &tr, &sys);
        fprintf(stdout, "\n");
        return snap.ok ? 0 : 1;
    }

    if (cfg->jsonl_mode) {
        install_signal_handlers();
        SparklesMetricsTracker tr;
        metrics_init(&tr);
        int interval = cfg->interval_ms > 0 ? cfg->interval_ms : 250;

        while (!g_sigint && !g_sigterm) {
            SparklesSnapshot snap;
            memset(&snap, 0, sizeof(snap));
            sparkles_fetch_snapshot(sess.host, sess.port, 3000, &snap);
            metrics_update(&tr, &snap);
            SparklesSysMetrics sys;
            memset(&sys, 0, sizeof(sys));
            sample_sys_metrics(&sys, sparkles_mono_ms());
            sparkles_print_snapshot_json(stdout, &snap, &tr, &sys);
            fprintf(stdout, "\n");
            fflush(stdout);
            sleep_interruptible(interval);
        }
        return 0;
    }

    if (cfg->once) {
        SparklesSnapshot snap;
        memset(&snap, 0, sizeof(snap));
        if (sparkles_fetch_snapshot(sess.host, sess.port, 3000, &snap) != 0) {
            fprintf(stderr, "sparkles: fetch failed: %s\n", snap.err);
            return 1;
        }
        SparklesMetricsTracker tr;
        metrics_init(&tr);
        metrics_update(&tr, &snap);
        SparklesSysMetrics sys;
        memset(&sys, 0, sizeof(sys));
        sample_sys_metrics(&sys, sparkles_mono_ms());

        int  cols  = detect_term_cols();
        bool color = !cfg->no_color && !env_no_color() &&
                     isatty(STDOUT_FILENO);
        bool ascii = cfg->ascii_only || !detect_utf8();
        if (cols <= 0) { cols = 100; }

        sparkles_render_snapshot_once(stdout, &snap, &tr, &sys,
                                      &sess, 1, cols, color, ascii);
        return snap.ok ? 0 : 1;
    }

    return 0;
}

/* ========================================================================== */
/* Section 16: Interactive TUI loop                                            */
/* ========================================================================== */

typedef struct {
    const SparklesTopConfig *cfg;

    SparklesSession sessions[SPARKLES_MAX_SESSIONS];
    int             num_sessions;
    int             current_idx;

    SparklesSnapshot       snap;
    SparklesMetricsTracker tr;
    SparklesSysMetrics     sys;

    bool paused;
    bool show_help;
    bool show_picker;
    int  picker_sel;
    int  scroll_row;
    int  interval_ms;
    int  cols;
    bool color;
    bool ascii;

    uint64_t last_poll_ms;
    uint64_t last_rescan_ms;
    uint64_t next_refresh_ms;
} TopState;

static void rescan_sessions(TopState *st, bool probe);

static int max_slot_scroll(int num_slots) {
    int rows = detect_term_rows();
    int max_display = rows > 0 ? rows - 16 : 10;
    if (max_display < 3) { max_display = 3; }
    return num_slots > max_display ? num_slots - max_display : 0;
}

static int process_key(TopState *st, char c) {
    if (c == 'q' || c == 'Q' || c == '\x03') {
        return 1;
    }

    /* Help overlay closes on any non-quit key (matches "Press any key to close"). */
    if (st->show_help) {
        st->show_help = false;
        return 0;
    }

    switch (c) {
    case 'p':
    case ' ':
        st->paused = !st->paused;
        return 0;

    case 'r':
    case 'R':
        st->next_refresh_ms = 0;
        st->last_rescan_ms  = 0;
        return 0;

    case 's':
    case 'S':
        if (st->show_picker) {
            st->show_picker = false;
        } else {
            st->show_picker = true;
            st->show_help   = false;
            rescan_sessions(st, true);
            st->last_rescan_ms = sparkles_mono_ms();
            st->picker_sel  = st->current_idx >= 0 ? st->current_idx : 0;
        }
        return 0;

    case '\t':
        if (st->num_sessions > 1 && st->current_idx >= 0) {
            st->current_idx = (st->current_idx + 1) % st->num_sessions;
            metrics_reset(&st->tr);
            st->scroll_row = 0;
            memset(&st->snap, 0, sizeof(st->snap));
            st->next_refresh_ms = 0;
        }
        return 0;

    case '+':
    case '=':
        if (st->interval_ms > 50) {
            st->interval_ms = st->interval_ms > 100
                                  ? st->interval_ms / 2
                                  : st->interval_ms - 10;
            if (st->interval_ms < 50) { st->interval_ms = 50; }
        }
        return 0;

    case '-':
    case '_':
        if (st->interval_ms < 5000) {
            st->interval_ms = st->interval_ms < 1000
                                  ? st->interval_ms + 100
                                  : st->interval_ms + 500;
            if (st->interval_ms > 5000) { st->interval_ms = 5000; }
        }
        return 0;

    case 'j':
        if (st->show_picker) {
            if (st->picker_sel < st->num_sessions - 1) { st->picker_sel++; }
        } else {
            int max_scroll = max_slot_scroll(st->snap.num_slots);
            if (st->scroll_row < max_scroll) {
                st->scroll_row++;
            } else if (st->scroll_row > max_scroll) {
                st->scroll_row = max_scroll;
            }
        }
        return 0;

    case 'k':
        if (st->show_picker) {
            if (st->picker_sel > 0) { st->picker_sel--; }
        } else {
            int max_scroll = max_slot_scroll(st->snap.num_slots);
            if (st->scroll_row > max_scroll) { st->scroll_row = max_scroll; }
            if (st->scroll_row > 0) { st->scroll_row--; }
        }
        return 0;

    case '?':
    case 'h':
    case 'H':
        st->show_help = true;
        st->show_picker = false;
        return 0;

    case '\r':
    case '\n':
        if (st->show_picker && st->picker_sel >= 0 &&
            st->picker_sel < st->num_sessions) {
            st->current_idx = st->picker_sel;
            st->show_picker = false;
            metrics_reset(&st->tr);
            st->scroll_row = 0;
            memset(&st->snap, 0, sizeof(st->snap));
            st->next_refresh_ms = 0;
        }
        return 0;

    default:
        return 0;
    }
}

static int process_input(TopState *st, const char *buf, ssize_t n) {
    for (ssize_t i = 0; i < n; i++) {
        char c = buf[i];

        if (c == '\x1b' && i + 2 < n && buf[i + 1] == '[') {
            char seq = buf[i + 2];
            if (st->show_help) {
                st->show_help = false;
            } else if (seq == 'A') {
                process_key(st, 'k');
            } else if (seq == 'B') {
                process_key(st, 'j');
            }
            i += 2;
            continue;
        }

        if (c == '\x1b') {
            if (st->show_help || st->show_picker) {
                st->show_help   = false;
                st->show_picker = false;
            }
            continue;
        }

        if (process_key(st, c) != 0) {
            return 1;
        }
    }
    return 0;
}

static void rescan_sessions(TopState *st, bool probe) {
    if (st->cfg->attach_target) { return; }

    char prev_id[64] = "";
    if (st->current_idx >= 0 && st->current_idx < st->num_sessions) {
        snprintf(prev_id, sizeof(prev_id), "%s",
                 st->sessions[st->current_idx].session_id);
    }

    SparklesSession found[SPARKLES_MAX_SESSIONS];
    int n = sparkles_discover_sessions(found, SPARKLES_MAX_SESSIONS,
                                       probe, 200);
    if (n < 0) { return; }

    /* When rescanning without HTTP probing, preserve cached probe metadata
     * for matching sessions so the Session Picker never wipes live fields. */
    if (!probe) {
        for (int i = 0; i < n; i++) {
            int old_idx = find_session_idx(st->sessions, st->num_sessions,
                                           found[i].session_id);
            if (old_idx >= 0) {
                const SparklesSession *old = &st->sessions[old_idx];
                found[i].reachable      = old->reachable;
                found[i].active_slots   = old->active_slots;
                found[i].max_batch      = old->max_batch;
                found[i].kv_pages_used  = old->kv_pages_used;
                found[i].kv_pages_total = old->kv_pages_total;
                found[i].uptime_sec     = old->uptime_sec;
                if (old->status_str[0] && !found[i].status_str[0]) {
                    snprintf(found[i].status_str, sizeof(found[i].status_str),
                             "%s", old->status_str);
                }
                if (old->model[0] && !found[i].model[0]) {
                    snprintf(found[i].model, sizeof(found[i].model),
                             "%s", old->model);
                }
                if (old->arch[0] && !found[i].arch[0]) {
                    snprintf(found[i].arch, sizeof(found[i].arch),
                             "%s", old->arch);
                }
            }
        }
    }

    memcpy(st->sessions, found, (size_t)n * sizeof(SparklesSession));
    st->num_sessions = n;

    st->current_idx = -1;
    if (prev_id[0]) {
        st->current_idx = find_session_idx(st->sessions, n, prev_id);
    }
    if (st->current_idx < 0 && n > 0) {
        st->current_idx = 0;
        for (int i = 0; i < n; i++) {
            if (st->sessions[i].reachable) {
                st->current_idx = i;
                break;
            }
        }
        metrics_reset(&st->tr);
        memset(&st->snap, 0, sizeof(st->snap));
    }

    if (st->picker_sel >= n) {
        st->picker_sel = n > 0 ? n - 1 : 0;
    }
}

static void poll_current_session(TopState *st) {
    if (st->current_idx < 0 || st->current_idx >= st->num_sessions) {
        return;
    }

    const SparklesSession *sess = &st->sessions[st->current_idx];
    SparklesSnapshot       new_snap;
    memset(&new_snap, 0, sizeof(new_snap));

    int rc = sparkles_fetch_snapshot(sess->host, sess->port, 1500, &new_snap);
    if (rc == 0 && new_snap.ok) {
        st->snap = new_snap;
        int max_scroll = max_slot_scroll(st->snap.num_slots);
        if (st->scroll_row > max_scroll) {
            st->scroll_row = max_scroll;
        }
        st->sessions[st->current_idx].reachable = true;
        if (new_snap.model[0]) {
            snprintf(st->sessions[st->current_idx].model,
                     sizeof(st->sessions[st->current_idx].model),
                     "%s", new_snap.model);
        }
        st->sessions[st->current_idx].active_slots   = new_snap.active_slots;
        st->sessions[st->current_idx].max_batch      = new_snap.max_batch;
        st->sessions[st->current_idx].kv_pages_used  = new_snap.kv_pages_used;
        st->sessions[st->current_idx].kv_pages_total = new_snap.kv_pages_total;
    } else {
        st->snap.ok = false;
        snprintf(st->snap.err, sizeof(st->snap.err), "%s", new_snap.err);
        st->sessions[st->current_idx].reachable = false;
    }

    metrics_update(&st->tr, &st->snap);
    sample_sys_metrics(&st->sys, sparkles_mono_ms());
}

static void emit_interactive_frame(TopState *st) {
    FrameCtx ctx;
    frame_ctx_init(&ctx);

    ctx.snap         = &st->snap;
    ctx.tr           = &st->tr;
    ctx.sys          = &st->sys;
    ctx.sess         = (st->current_idx >= 0 &&
                        st->current_idx < st->num_sessions)
                           ? &st->sessions[st->current_idx]
                           : NULL;
    ctx.num_sessions = st->num_sessions;
    ctx.current_idx  = st->current_idx;
    ctx.cols         = st->cols;
    ctx.color        = st->color;
    ctx.ascii        = st->ascii;
    ctx.paused       = st->paused;
    ctx.interval_ms  = st->interval_ms;
    ctx.scroll_row   = st->scroll_row;
    ctx.show_help    = st->show_help;
    ctx.show_picker  = st->show_picker;
    ctx.picker_sel   = st->picker_sel;
    ctx.all_sessions     = st->sessions;
    ctx.all_num_sessions = st->num_sessions;

    if (st->paused) {
        ctx.status = STATUS_PAUSED;
    } else if (st->current_idx < 0) {
        ctx.status = STATUS_WAITING;
    } else if (!st->snap.ok) {
        ctx.status = STATUS_RECONNECTING;
    } else {
        ctx.status = STATUS_LIVE;
    }

    palette_init(&ctx.pal, st->color);
    glyphs_init(&ctx.glyphs, st->ascii);

    FrameBuf content;
    fb_init(&content);
    render_frame_content(&content, &ctx);

    FrameBuf out;
    fb_init(&out);
    fb_append(&out, "\x1b[?2026h");
    fb_append(&out, "\x1b[H");

    if (content.data && content.len > 0) {
        size_t start = 0;
        for (size_t i = 0; i <= content.len; i++) {
            if (i == content.len || content.data[i] == '\n') {
                if (i > start) {
                    fb_appendn(&out, content.data + start, i - start);
                }
                fb_append(&out, "\x1b[K");
                if (i < content.len) { fb_append(&out, "\r\n"); }
                start = i + 1;
            }
        }
    }

    fb_append(&out, "\x1b[J");
    fb_append(&out, "\x1b[?2026l");

    if (out.data && out.len > 0) {
        write_all(STDOUT_FILENO, out.data, out.len);
    }

    fb_free(&out);
    fb_free(&content);
}

static int run_interactive(const SparklesTopConfig *cfg) {
    TopState st;
    memset(&st, 0, sizeof(st));
    st.cfg = cfg;

    st.color = !cfg->no_color && !env_no_color() &&
               isatty(STDOUT_FILENO);
    st.ascii = cfg->ascii_only || !detect_utf8();
    st.cols  = detect_term_cols();
    if (st.cols <= 0) { st.cols = 80; }
    st.interval_ms = cfg->interval_ms > 0 ? cfg->interval_ms : 250;

    install_signal_handlers();

    if (!enter_raw_mode()) {
        fprintf(stderr, "sparkles: stdin is not a terminal\n");
        return 1;
    }
    atexit(cleanup_at_exit);

    write_all(STDOUT_FILENO, "\x1b[?1049h\x1b[?25l", 16);
    g_alt_screen = true;

    metrics_init(&st.tr);

    if (cfg->attach_target) {
        char err[256];
        SparklesSession s;
        memset(&s, 0, sizeof(s));
        if (sparkles_resolve_target(cfg->attach_target, &s, err,
                                    sizeof(err)) != 0) {
            restore_terminal();
            fprintf(stderr, "sparkles: %s\n", err);
            return 1;
        }
        s.source = SRC_EXPLICIT;
        st.sessions[0] = s;
        st.num_sessions = 1;
        st.current_idx  = 0;
    } else {
        rescan_sessions(&st, true);
    }

    st.last_poll_ms    = 0;
    st.last_rescan_ms  = sparkles_mono_ms();
    st.next_refresh_ms = 0;

    while (!g_sigint && !g_sigterm) {
        uint64_t now = sparkles_mono_ms();

        if (g_sigwinch) {
            g_sigwinch = 0;
            int c = detect_term_cols();
            if (c > 0) { st.cols = c; }
        }

        if (!cfg->attach_target) {
            if (st.current_idx < 0) {
                if (now - st.last_rescan_ms >= 1000) {
                    st.last_rescan_ms = now;
                    rescan_sessions(&st, true);
                }
            } else if (now - st.last_rescan_ms >= 3000) {
                st.last_rescan_ms = now;
                rescan_sessions(&st, false);
            }
        }

        if (st.current_idx >= 0 && !st.paused &&
            now >= st.next_refresh_ms) {
            poll_current_session(&st);
            st.last_poll_ms    = now;
            st.next_refresh_ms = now + (uint64_t)st.interval_ms;
        }

        emit_interactive_frame(&st);

        int timeout_ms;
        if (st.paused || st.current_idx < 0) {
            timeout_ms = 500;
        } else {
            uint64_t n2 = sparkles_mono_ms();
            if (n2 >= st.next_refresh_ms) {
                timeout_ms = 0;
            } else {
                uint64_t rem = st.next_refresh_ms - n2;
                timeout_ms   = rem > 250 ? 250 : (int)rem;
            }
        }

        struct pollfd pfd = { STDIN_FILENO, POLLIN, 0 };
        int prc = poll(&pfd, 1, timeout_ms);
        if (prc > 0 && (pfd.revents & POLLIN)) {
            char    buf[64];
            ssize_t nr = read(STDIN_FILENO, buf, sizeof(buf));
            if (nr > 0) {
                if (process_input(&st, buf, nr) != 0) { break; }
            } else if (nr == 0) {
                break;
            } else if (errno != EINTR) {
                break;
            }
        }
    }

    restore_terminal();
    return 0;
}

/* ========================================================================== */
/* Section 17: sparkles_run_top (public)                                       */
/* ========================================================================== */

int sparkles_run_top(const SparklesTopConfig *cfg) {
    if (!cfg) { return 1; }

    if (cfg->once || cfg->json_mode || cfg->jsonl_mode) {
        return run_non_interactive(cfg);
    }

    return run_interactive(cfg);
}
