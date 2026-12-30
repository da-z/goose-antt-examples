#ifndef GOOSE_BENCH_EXEC_H
#define GOOSE_BENCH_EXEC_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <sys/wait.h>

static inline int64_t goose_exec_cmd(sl_u8 cmd, sl_u8 buf, int64_t *out_len) {
    if (out_len) *out_len = 0;
    char *cstr = (char *)malloc((size_t)cmd.len + 1);
    if (!cstr) return -1;
    if (cmd.len > 0) memcpy(cstr, cmd.data, (size_t)cmd.len);
    cstr[cmd.len] = '\0';

    FILE *fp = popen(cstr, "r");
    free(cstr);
    if (!fp) return -1;

    int64_t total = 0;
    char tmp[1024];
    size_t n = 0;
    while ((n = fread(tmp, 1, sizeof(tmp), fp)) > 0) {
        if (total < buf.len) {
            int64_t avail = buf.len - total;
            int64_t take = ((int64_t)n < avail) ? (int64_t)n : avail;
            memcpy(buf.data + total, tmp, (size_t)take);
            total += take;
        }
    }
    int status = pclose(fp);
    if (out_len) *out_len = total;
    if (status == -1) return -1;
    if (WIFEXITED(status)) return (int64_t)WEXITSTATUS(status);
    return -1;
}

#endif
