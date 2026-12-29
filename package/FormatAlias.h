/* SPDX-License-Identifier: MIT */
#ifndef FUXI_FORMAT_ALIAS_H
#define FUXI_FORMAT_ALIAS_H
#include <stdint.h>
/* CMCapture names its intermediate surfaces after Apple's compressed formats: a level ('&' lossless, '-', '/' and '|' lossy) before the
 * short name of a format. With cam-format-alias=1 NativeMetal registers those names in the capture processes with the layout of the plain
 * format (NativeMetalCameraFormats.h), so here they read as that format. '&BGA' and '&RhA' keep their name: scanout uses them for UBWC. */
static inline uint32_t fuxiPlainFormat(uint32_t format)
{
#define FUXI_CC(a, b, c, d) (uint32_t(a) << 24 | uint32_t(b) << 16 | uint32_t(c) << 8 | uint32_t(d))
    const uint32_t level = format >> 24;
    if (level != '&' && level != '-' && level != '/' && level != '|') return format;
    switch (format & 0xffffffu) {
    case FUXI_CC(0, '8', 'f', '0'): return FUXI_CC('4', '2', '0', 'f');
    case FUXI_CC(0, '8', 'v', '0'): return FUXI_CC('4', '2', '0', 'v');
    case FUXI_CC(0, '8', 'f', '2'): return FUXI_CC('4', '2', '2', 'f');
    case FUXI_CC(0, '8', 'v', '2'): return FUXI_CC('4', '2', '2', 'v');
    case FUXI_CC(0, '8', 'f', '4'): return FUXI_CC('4', '4', '4', 'f');
    case FUXI_CC(0, '8', 'v', '4'): return FUXI_CC('4', '4', '4', 'v');
    case FUXI_CC(0, 'x', 'f', '0'): return FUXI_CC('p', 'f', '2', '0');
    case FUXI_CC(0, 'x', 'v', '0'): return FUXI_CC('p', '4', '2', '0');
    case FUXI_CC(0, 'x', 'f', '2'): return FUXI_CC('p', 'f', '2', '2');
    case FUXI_CC(0, 'x', 'v', '2'): return FUXI_CC('p', '4', '2', '2');
    case FUXI_CC(0, 'x', 'f', '4'): return FUXI_CC('p', 'f', '4', '4');
    case FUXI_CC(0, 'x', 'v', '4'): return FUXI_CC('p', '4', '4', '4');
    case FUXI_CC(0, 'h', 'f', '0'): return FUXI_CC('h', 'f', '2', '0');
    case FUXI_CC(0, 'L', '0', 'h'): return FUXI_CC('L', '0', '0', 'h');
    case FUXI_CC(0, 'B', 'G', 'A'): return level == '&' ? format : FUXI_CC('B', 'G', 'R', 'A');
    case FUXI_CC(0, 'R', 'h', 'A'): return level == '&' ? format : FUXI_CC('R', 'G', 'h', 'A');
    default: return format;
    }
#undef FUXI_CC
}
#endif
