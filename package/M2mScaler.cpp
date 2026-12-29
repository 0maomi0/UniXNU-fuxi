/* SPDX-License-Identifier: MIT */
/* The M2M scaler service (m2m=1): what IOSurfaceAccelerator.framework opens as AppleM2ScalerCSCDriver, with the work done by compute
 * shaders on the A740 (M2mPlan.h, scripts/m2m/).
 *
 * Interface: the framework's requests as the 24A446 framework sends them and the 24A446 kext's method table takes them (addresses in
 * the M2M report): selector 1 the transform (0x1b0 bytes), 4 a custom filter, 5 the accelerator's ID, 10 the client's priority. A request
 * this backend cannot do exactly answers kIOReturnUnsupported and touches neither surface.
 *
 * Identity: the original kext is loaded in this kernel (IOMobileGraphicsFamily links against it) and matches no hardware, so its class
 * exists and has no instance. IOServiceMatching finds services by class, so this service's metaclass names the original's as its parent;
 * the C++ object is a plain IOService. Nothing in the kernel looks the scaler up: IOMobileGraphicsFamily uses only its scheduler and
 * fixed-point helpers.
 *
 * GPU: one connection of the kernel's own (native_adreno_open_service_client) with its own address space and queue range. Every submission
 * goes through the driver's one submission path with the processes', under its lock, with its fences, preemption and recovery. The
 * connection exists from the first transform to the close of the last client (with m2m-linger=1 until 5 s after its last use), and one
 * thread owns it.
 *
 * Counters: M2m* properties (ioreg -p AppleM2ScalerCSCDriver), brought up to date by the transforms, at most twice a second.
 *
 * Boot arguments: m2m=0 (default) publishes nothing; m2m=1 publishes the service to cameracaptured; m2m=2 to every process. m2m-vt=1 also
 * lets VideoToolbox register the scaler for its pixel transfers (see refusesVideoToolbox). Off unless set to 1:
 *   m2m-linger     keep the GPU connection for 5 s after the last client: VideoToolbox opens a client per frame
 *   m2m-cache      keep imported surfaces wired and mapped until idle for 1 s
 *   m2m-fence      wait for another client's writes by their fence instead of polling
 *   m2m-coherent   map the destination coherent with the CPU caches: no cache maintenance over it
 *   m2m-convert    8 and 10 bit samples and full and video range convert, and surfaces whose primaries or transfer functions differ are
 *                  refused instead of copied */
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <IOKit/IOPlatformExpert.h>
#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <kern/clock.h>
#include <kern/thread.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSMetaClass.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSString.h>
#include <mach/kmod.h>
#include <pexpert/pexpert.h>
#include <string.h>
#include <sys/systm.h>
#include "NativeAdrenoABI.h"
#include "M2mPlan.h"

extern "C" {
extern kmod_info_t g_kernel_kmod_info;
uint64_t mach_absolute_time(void);
void proc_selfname(char *, int);
/* The board's IOSurface binding (build-fuxi-legacy-display-27.py) */
OSObject *native_legacy_surface_lookup(OSObject *root, uint32_t surface_id, task_t task);
IOMemoryDescriptor *native_legacy_surface_descriptor(OSObject *surface);
uint64_t native_legacy_surface_width(OSObject *surface);
uint64_t native_legacy_surface_height(OSObject *surface);
uint64_t native_legacy_surface_stride(OSObject *surface);
uint32_t native_legacy_surface_format(OSObject *surface);
uint32_t native_legacy_surface_planes(OSObject *surface);
uint64_t fuxi_surface_plane_offset(OSObject *surface, uint32_t plane);
uint64_t fuxi_surface_plane_stride(OSObject *surface, uint32_t plane);
uint64_t fuxi_surface_plane_width(OSObject *surface, uint32_t plane);
uint64_t fuxi_surface_plane_height(OSObject *surface, uint32_t plane);
void fuxi_surface_attachments(OSObject *surface, void *out, size_t *bytes);   /* IOSurface::getBulkAttachments */
/* drivers/Adreno740: a kernel service's GPU connection, memory for it, and the writers of a surface on either ring */
IOReturn native_adreno_open_service_client(IOUserClient **handler) __attribute__((weak_import));
IOReturn native_adreno_service_import(IOUserClient *client, IOMemoryDescriptor *descriptor, uint64_t *handle) __attribute__((weak_import));
IOReturn native_adreno_service_wait_writers(uint64_t first_pa, uint32_t timeout_ms) __attribute__((weak_import));
IOReturn native_adreno_service_writer_fence(IOUserClient *client, const uint64_t *first_pa, unsigned count, uint64_t *fence) __attribute__((weak_import));
/* The GPU's frequency governor (GpuPowerProbe.cpp): [1] is the level it runs at. */
extern volatile uint32_t native_gpu_dcvs[15] __attribute__((weak_import));
void fuxi_m2m_probe(void);
}

namespace {
/* IOSurfaceAccelerator.framework's transform record. */
struct Transform {
    uint32_t src, dst;                      /* IOSurface IDs */
    uint64_t callback, refcon, argument;    /* asynchronous when callback is set */
    uint64_t flags;
    uint64_t sx, sy, sw, sh;                /* 16.16 */
    uint32_t srcWidth, srcHeight;
    uint64_t zero[2];
    uint32_t dx, dy, dw, dh, dstWidth, dstHeight;
    uint32_t srcEvent, pad0; uint64_t srcWait, srcSignal;
    uint32_t dstEvent, pad1; uint64_t dstWait, dstSignal;
    uint32_t alphaOverride, border[8];      /* X, Y, width, height, then alpha, red or luma, green or Cb, blue or Cr */
    uint16_t fill[4];                       /* write-only mode: alpha, red or luma, green or Cb, blue or Cr */
    uint32_t pad2[2], histogram[13];
    struct {uint32_t type, pad; uint64_t data; uint32_t bytes, outType; uint64_t out; uint32_t outBytes, pad1;} comm[4];
};
static_assert(sizeof(Transform) == 0x1b0 && __builtin_offsetof(Transform, flags) == 0x20 && __builtin_offsetof(Transform, sx) == 0x28 &&
              __builtin_offsetof(Transform, dx) == 0x60 && __builtin_offsetof(Transform, srcEvent) == 0x78 && __builtin_offsetof(Transform, dstEvent) == 0x90 &&
              __builtin_offsetof(Transform, alphaOverride) == 0xa8 && __builtin_offsetof(Transform, fill) == 0xcc &&
              __builtin_offsetof(Transform, histogram) == 0xdc && __builtin_offsetof(Transform, comm) == 0x110, "transform record");
struct FilterArgs {uint32_t vRatio, vTaps, vPhases, hRatio, hTaps, hPhases; uint64_t coefficients;};   /* ratios: destination / source, 17.15 */
static_assert(sizeof(FilterArgs) == 0x20, "filter record");

/* The flags whose work this backend does, and those that ask for nothing here (power, priority, dithering of a deeper pipe, hints). */
constexpr uint64_t kTransformBits = 7, kCustomFilter = 0x40, kWriteOnly = 0x2000000000000ull;
constexpr uint64_t kHints = 0x100 /* OptOutBlitClip */ | 0x200 /* LockInScaler */ | 0x400 /* SkipAsyncCallback */ | 0x1000 /* FixUpscaling */ |
    0x6000 /* DitherControl */ | 0x38000 /* chroma siting, from the destination's attachments */ | 0x80000000ull /* DisablePseudoLinearScaling */ |
    0x800000000ull /* UnwireSurface */ | 0x100000000000ull /* HtpcLargeHeaders */ | 0x400000000000ull /* NoPowerEarlyBail */ |
    0x1000000000000ull /* ITUVariantCSCEnable */ | 0x8000000000000ull /* ReducedPrecisionFractionalOffsets */ |
    0x10000000000000ull /* NoCoalesceAsyncIOFenceWrites */ | 0x20000000000000ull /* DestinationSurfaceDisplayBound */ |
    0x80000000000000ull /* DefaultChromaDownsample */ | 0x200000000000000ull /* LegacyOddSizeYCbCrPixelExtension */;

constexpr const char *kDictKey = "IOSurfaceAcceleratorCapabilitiesDict";
constexpr uint32_t kCodeStride = 0x4000, kCoefAt = M2mShaderCount * kCodeStride, kCmdAt = kCoefAt + 0x2000, kBoBytes = kCoefAt + 0x8000, kStampAt = kBoBytes - 64, kFilters = 8, kKinds = 24, kWindow = 256, kCached = 24;
constexpr uint64_t kSlotBytes = 0x10000000ull;       /* one imported surface's address range */
constexpr uint64_t kWaitNs = 1000000000ull, kLingerNs = 5000000000ull, kIdleNs = 1000000000ull, kCacheBytes = 0x10000000ull;
constexpr uint32_t kPluginPriorityNormal = 1, kWritersMs = 500;

unsigned gMode, gVideoToolbox, gLinger, gCache, gFence, gCoherent, gConvert;
const OSMetaClass *gServiceMeta, *gClientMeta;

struct Filter {uint32_t v, h, used; uint32_t c[M2mFilterWords];};
/* Where a request's time goes, in microseconds. Gpu is the part of Wait the shaders ran, by the GPU's counter; the rest of Wait is other work
 * ahead on the ring and the way back to the thread. Queue is the wait for the service's thread. */
enum Stage {Lookup, Queue, Connect, Import, Writers, Submit, Wait, Gpu_, Free, Total, OpenClient, Stages};
constexpr const char *kStageNames[Stages] = {"lookup", "queue", "connect", "import", "writers", "submit", "wait", "gpu", "free", "total", "open"};
struct Request {const Transform *t; const M2mFormat *format, *from; OSObject *src, *dst; const uint32_t *filter; IOReturn status; uint32_t us[Stages]; bool done;};
struct Colour {uint8_t matrix, primaries, transfer;};      /* H.273 code points; 0 and 2 unspecified */
Colour colourOf(OSObject *surface)
{
    uint8_t all[0x84] = {};
    size_t bytes = sizeof all;
    fuxi_surface_attachments(surface, all, &bytes);
    return {all[0x3a], all[0x3b], all[0x3c]};      /* IOSurfaceColorAndSpatialKeysStruct */
}
/* Whether Apple's scaler leaves the colours alone between two surfaces: it converts when the primaries or the transfer function differ, and passes
 * the samples of another matrix. VideoToolbox names all three on both surfaces before it asks. */
bool sameColours(const Colour &a, const Colour &b)
{
    const auto curve = [](uint8_t t) {return t == 6 || t == 14 || t == 15 ? uint8_t(1) : t;};      /* one curve under four numbers */
    const auto same = [](uint8_t x, uint8_t y) {return !x || !y || x == 2 || y == 2 || x == y;};
    return same(a.primaries, b.primaries) && same(curve(a.transfer), curve(b.transfer));
}

/* What the requests of one shape cost. */
struct Kind {uint32_t from, format, sw, sh, dw, dh, flags, count, failures, maxUs; uint64_t us, gpuUs;};
struct Window {uint32_t count, max[Stages]; uint64_t sum[Stages], mhz;};


char letter(uint32_t fourcc, unsigned i) {const char v = char(fourcc >> (24 - 8 * i)); return v > 31 && v < 127 ? v : '.';}
uint32_t distance(uint32_t a, uint32_t b) {return a > b ? a - b : b - a;}
uint32_t microseconds(uint64_t from, uint64_t to)
{
    uint64_t ns = 0;
    absolutetime_to_nanoseconds(to - from, &ns);
    return uint32_t(ns / 1000);
}
bool passed(uint64_t since, uint64_t ns)
{
    uint64_t spent = 0;
    absolutetime_to_nanoseconds(mach_absolute_time() - since, &spent);
    return spent >= ns;
}
/* Microseconds since *mark, which moves to now. */
uint32_t lap(uint64_t *mark)
{
    const uint64_t now = mach_absolute_time(), from = *mark;
    *mark = now;
    return microseconds(from, now);
}

/* The service's one GPU connection. Used only by the service's thread. */
class Gpu {
    IOUserClient *client_ = nullptr;
    IOMemoryMap *map_ = nullptr;
    uint8_t *cpu_ = nullptr;
    uint64_t bo_ = 0, base_ = 0;
    uint32_t slot_ = 0;
    IOReturn call(uint32_t method, const void *in, size_t inBytes, void *out, size_t outBytes) {
        IOExternalMethodArguments a{};
        a.version = kIOExternalMethodArgumentsCurrentVersion;
        a.selector = method;
        a.structureInput = in; a.structureInputSize = uint32_t(inBytes);
        a.structureOutput = out; a.structureOutputSize = uint32_t(outBytes);
        return client_->externalMethod(method, &a, nullptr, nullptr, nullptr);
    }
public:
    bool dead = false;      /* a connection that could not be closed: its work may still run, so nothing of it is reused */
    IOReturn open() {
        if (dead) return kIOReturnNotReady;
        if (client_) return kIOReturnSuccess;
        if (!native_adreno_open_service_client || !native_adreno_service_import || !native_adreno_service_wait_writers) return kIOReturnUnsupported;
        IOReturn s = native_adreno_open_service_client(&client_);
        if (s || !client_) {client_ = nullptr; return s ? s : kIOReturnNotReady;}
        const NativeAdrenoAbiPriority priority{kPluginPriorityNormal, kPluginPriorityNormal};
        NativeAdrenoAbiDeviceInfo info{};
        NativeAdrenoAbiBoAllocReply made{};
        const NativeAdrenoAbiBoAlloc alloc{kBoBytes, 14, 0};
        NativeAdrenoAbiBoCpuMapReply cpu{};
        IOMemoryDescriptor *memory = nullptr;
        IOOptionBits options = 0;
        s = call(NativeAdrenoMethodGetDeviceInfo, nullptr, 0, &info, sizeof info);
        if (!s && (info.chip_id != 0x43050a01u || info.va_size < (9 + kCached) * kSlotBytes)) s = kIOReturnUnsupported;
        if (!s) s = call(NativeAdrenoMethodSetPriority, &priority, sizeof priority, nullptr, 0);
        if (!s) s = call(NativeAdrenoMethodBoAlloc, &alloc, sizeof alloc, &made, sizeof made);
        if (!s) {
            base_ = info.va_start; bo_ = made.handle;
            const NativeAdrenoAbiBoMap map{bo_, base_, 3, 0, 2, 0};
            NativeAdrenoAbiBoMapReply at{};
            s = call(NativeAdrenoMethodBoMap, &map, sizeof map, &at, sizeof at);
        }
        if (!s) {const NativeAdrenoAbiBoCpuMap ask{bo_}; s = call(NativeAdrenoMethodBoCpuMap, &ask, sizeof ask, &cpu, sizeof cpu);}
        if (!s) s = client_->clientMemoryForType(cpu.token, &options, &memory);
        if (!s) {
            map_ = memory ? memory->createMappingInTask(kernel_task, 0, options) : nullptr;
            cpu_ = map_ && map_->getLength() >= kBoBytes ? reinterpret_cast<uint8_t *>(map_->getVirtualAddress()) : nullptr;
            if (!cpu_) s = kIOReturnVMError;
        }
        if (memory) memory->release();
        if (s) {close(); return s;}
        for (unsigned i = 0; i < M2mShaderCount; ++i) memcpy(cpu_ + i * kCodeStride, m2m_shaders[i].code, m2m_shaders[i].codeBytes);
        return kIOReturnSuccess;
    }
    /* Waits for the connection's work, then unmaps and frees everything. */
    void close() {
        if (map_) {map_->release(); map_ = nullptr;}
        cpu_ = nullptr; bo_ = 0;
        if (!client_) return;
        if (client_->clientClose()) {dead = true; IOLog("[m2m] GPU connection did not close; the scaler stays off until reboot\n"); return;}
        client_->release();
        client_ = nullptr;
        dead = false;
        for (Cached &c : cache_) if (c.memory) {c.memory->release(); c = Cached{};}      /* unwired with the connection */
        live = 0; bytes = 0;
    }
    struct Import {uint64_t handle, iova;};
    /* With m2m-cache=1 an import stays wired and mapped until it has been idle for a second. An entry holds the surface's memory descriptor, which
     * cannot be reused for other memory meanwhile, and is made anew when its first page or length differs or it must become writable. */
    struct Cached {IOMemoryDescriptor *memory; uint64_t first, bytes, used; Import in; bool write, held;};
    uint32_t hits = 0, misses = 0, live = 0;
    uint64_t bytes = 0;
    IOReturn import(IOMemoryDescriptor *memory, bool write, Import *out, uint32_t *writersUs) {
        *out = Import{};
        Cached *kept = nullptr;
        IOReturn s = gCache ? find(memory, write, &kept) : map(memory, write, 0, out);
        if (kept) {*out = kept->in; kept->held = true;}
        /* What another client's GPU work still writes is not there to be read, and must not land on top of this result. */
        const uint64_t first = s ? 0 : firstPage(memory);
        uint64_t mark = mach_absolute_time();
        if (!s) s = first ? waitWriters(first) : kIOReturnVMError;
        *writersUs += lap(&mark);
        if (s) (void)drop(out);
        return s;
    }
    /* Lets go of the entries idle for `ns`, or of the longest idle one alone. False when there was none. */
    bool trim(uint64_t ns, bool oldest = false) {
        Cached *old = nullptr;
        bool any = false;
        for (Cached &c : cache_) {
            if (!c.memory || c.held) continue;
            if (oldest) {if (!old || c.used < old->used) old = &c;}
            else if (passed(c.used, ns)) any = forget(&c) || any;
        }
        return old ? forget(old) : any;
    }
    /* False when the GPU still holds the pages: they stay wired with the connection. */
    bool drop(Import *in) {
        for (Cached &c : cache_) if (in->handle && c.memory && c.in.handle == in->handle) {c.held = false; c.used = mach_absolute_time(); *in = Import{}; return true;}
        return unmap(in);
    }
private:
    static uint64_t firstPage(IOMemoryDescriptor *memory) {IOByteCount run = 0; return memory->getPhysicalSegment(0, &run, kIOMemoryMapperNone) & ~4095ull;}
    /* Polls both rings in steps of 1 ms; with m2m-fence=1 sleeps on the last writer of the other ring, this one keeping its order by itself. */
    IOReturn waitWriters(uint64_t first) {
        if (!gFence || !native_adreno_service_writer_fence) return native_adreno_service_wait_writers(first, kWritersMs);
        uint64_t fence = 0;
        const IOReturn s = native_adreno_service_writer_fence(client_, &first, 1, &fence);
        if (s || !fence) return s;
        const NativeAdrenoAbiWaitFence wait{fence, uint64_t(kWritersMs) * 1000000};
        return call(NativeAdrenoMethodWaitFence, &wait, sizeof wait, nullptr, 0);
    }
    bool unmap(Import *in) {
        if (in->handle) {
            const NativeAdrenoAbiBoFree ask{in->handle};
            if (call(NativeAdrenoMethodBoFree, &ask, sizeof ask, nullptr, 0)) return false;
        }
        *in = Import{};
        return true;
    }
    IOReturn map(IOMemoryDescriptor *memory, bool write, unsigned slot, Import *out) {
        const uint64_t length = memory->getLength();
        if (!length || (length & 4095) || length > kSlotBytes) return kIOReturnUnsupported;
        IOReturn s = native_adreno_service_import(client_, memory, &out->handle);
        if (s) return s;
        out->iova = base_ + (gCache ? 9 + uint64_t(slot) : 1 + slot_++ % 8) * kSlotBytes;   /* successive imports use different addresses */
        const NativeAdrenoAbiBoMap ask{out->handle, out->iova, write ? 3u : 1u, 0, 2, 0}, coherent{out->handle, out->iova, 3, 1, 3, 0};
        NativeAdrenoAbiBoMapReply at{};
        /* The driver refuses the coherent form for memory its owner maps uncached. */
        s = write && gCoherent ? call(NativeAdrenoMethodBoMap, &coherent, sizeof coherent, &at, sizeof at) : kIOReturnUnsupported;
        if (s) s = call(NativeAdrenoMethodBoMap, &ask, sizeof ask, &at, sizeof at);
        if (s) (void)unmap(out);
        return s;
    }
    bool forget(Cached *c) {
        if (!unmap(&c->in)) return false;
        c->memory->release();
        bytes -= c->bytes; --live;
        *c = Cached{};
        return true;
    }
    IOReturn find(IOMemoryDescriptor *memory, bool write, Cached **out) {
        const uint64_t length = memory->getLength();
        for (Cached &c : cache_) if (c.memory == memory) {
            if (c.bytes == length && c.first == firstPage(memory) && (c.write || !write)) {++hits; *out = &c; return kIOReturnSuccess;}
            if (c.held || !forget(&c)) return kIOReturnBusy;
        }
        while (live && bytes + length > kCacheBytes && trim(0, true)) {}
        for (unsigned tries = 0; tries < 2; ++tries) {
            for (Cached &c : cache_) if (!c.memory) {
                Import made{};
                IOReturn s = map(memory, write, unsigned(&c - cache_), &made);
                /* An idle entry may share pages with this surface under other attributes. */
                if (s && s != kIOReturnUnsupported && trim(0)) s = map(memory, write, unsigned(&c - cache_), &made);
                if (s) return s;
                memory->retain();
                c = Cached{memory, firstPage(memory), length, 0, made, write, false};
                ++misses; ++live; bytes += length;
                *out = &c;
                return kIOReturnSuccess;
            }
            if (!trim(0, true)) break;
        }
        return kIOReturnNoResources;
    }
    Cached cache_[kCached] = {};
public:
    static size_t stamp(uint32_t *out, uint64_t at) {
        const size_t n = sizeof m2m_stamp / 4;
        memcpy(out, m2m_stamp, sizeof m2m_stamp);
        out[n - 2] = uint32_t(at); out[n - 1] = uint32_t(at >> 32);
        return n;
    }
    IOReturn run(M2mJob &j, const Import *src, const Import &dst, uint32_t us[Stages]) {
        uint64_t mark = mach_absolute_time();
        size_t at = 0;
        const size_t room = (kStampAt - kCmdAt - sizeof m2m_stamp) / 4;
        volatile uint64_t *stamps = reinterpret_cast<volatile uint64_t *>(cpu_ + kStampAt);
        stamps[0] = 0; stamps[1] = 0;
        uint32_t *cmd = reinterpret_cast<uint32_t *>(cpu_ + kCmdAt);
        memcpy(cmd, m2m_preamble, sizeof m2m_preamble); at = sizeof m2m_preamble / 4;
        at += stamp(cmd + at, base_ + kStampAt);
        M2mBank *bank = IONewData(M2mBank, 2);
        IOReturn s = bank ? kIOReturnSuccess : kIOReturnNoMemory;
        for (unsigned p = 0; !s && p < j.format->planes; ++p) {
            const uint32_t coef = kCoefAt + p * M2mTableBytes;
            uint32_t k[M2mParamDwords], shader = 0;
            size_t n = 0;
            if (m2mPlan(j, p, bank, reinterpret_cast<int16_t (*)[M2mTableTaps]>(cpu_ + coef), base_ + coef, k, &shader))
                n = m2mEmit(m2m_shaders[shader], base_ + shader * kCodeStride, k, cmd + at, room - at);
            if (!n) s = kIOReturnUnsupported;
            at += n;
        }
        if (bank) IODeleteData(bank, M2mBank, 2);
        if (s) return s;
        at += stamp(cmd + at, base_ + kStampAt + 8);
        __asm__ volatile("dsb sy" ::: "memory");
        NativeAdrenoAbiSubmitScoped *submit = IONewZeroData(NativeAdrenoAbiSubmitScoped, 1);
        if (!submit) return kIOReturnNoMemory;
        unsigned imports = 0;
        submit->buffer_count = 1;
        submit->buffers[0] = {bo_, base_ + kCmdAt, at * 4};
        if (src) submit->buffers[1 + imports++] = {src->handle, 0, NativeAdrenoScopedImportRead};
        submit->buffers[1 + imports++] = {dst.handle, 0, NativeAdrenoScopedImportReadWrite};
        submit->reserved = NativeAdrenoSubmitScopedImports | imports;
        NativeAdrenoAbiSubmitReply reply{};
        s = call(NativeAdrenoMethodSubmit, submit, sizeof *submit, &reply, sizeof reply);
        IODeleteData(submit, NativeAdrenoAbiSubmitScoped, 1);
        us[Submit] = lap(&mark);
        if (s) return s;
        const NativeAdrenoAbiWaitFence wait{reply.fence, kWaitNs};
        s = call(NativeAdrenoMethodWaitFence, &wait, sizeof wait, nullptr, 0);
        us[Wait] = lap(&mark);
        const uint64_t from = stamps[0], to = stamps[1];
        if (!s && from && to > from) us[Gpu_] = uint32_t((to - from) * 10 / 192);     /* 19.2 MHz */
        return s;
    }
};
} // namespace

class FuxiM2mClient;
class FuxiM2mScaler : public IOService {
    friend class FuxiM2mClient;
    IOLock *gate_ = nullptr;      /* one transform at a time */
    IOLock *lock_ = nullptr;      /* the fields below */
    Request *request_ = nullptr;
    uint32_t clients_ = 0;
    bool idle_ = false;           /* the last client closed */
    thread_t reader_ = nullptr, opener_ = nullptr;   /* who last read the capabilities with no open just before, and who last opened */
    uint64_t readAt_ = 0, openAt_ = 0;
    IOLock *stats_ = nullptr;     /* the counters */
    uint32_t transforms_ = 0, failures_ = 0, lastStatus_ = 0, opened_ = 0, unlisted_ = 0, peak_[Stages] = {};
    uint64_t openSum_ = 0, shownAt_ = 0;
    Window now_ = {}, last_ = {};
    Kind kinds_[kKinds] = {};
    OSObject *root_ = nullptr;
    Gpu gpu_;

    static void threadMain(void *self, wait_result_t) {static_cast<FuxiM2mScaler *>(self)->work();}
    [[noreturn]] void work();
    IOReturn perform(Request &r);
    static bool describe(OSObject *surface, const M2mFormat &f, uint64_t bytes, uint64_t gpu, M2mSurface *out);
    OSObject *surfaceRoot();
    void noteRead() const;
    bool refusesVideoToolbox();
    void count(const Request &r, IOReturn status, uint32_t from, uint32_t to);
    void show();
    void clientClosed();
    OSDictionary *capabilities();
public:
    class MetaClass : public OSMetaClass {
    public:
        explicit MetaClass(const OSMetaClass *parent) : OSMetaClass("FuxiM2mScaler", parent, sizeof(FuxiM2mScaler)) {}
        OSObject *alloc() const override {return nullptr;}
    };
    const OSMetaClass *getMetaClass() const override {return gServiceMeta;}
    FuxiM2mScaler() : IOService(gServiceMeta) {gServiceMeta->instanceConstructed();}
    static void *operator new(size_t size);
    static void operator delete(void *memory, size_t size);
    bool publish();
    IOReturn submit(Request &r);
    IOReturn newUserClient(task_t task, void *security, UInt32 type, OSDictionary *properties, IOUserClient **handler) override;
    OSObject *copyProperty(const OSSymbol *key) const override {if (key && key->isEqualTo(kDictKey)) noteRead(); return IORegistryEntry::copyProperty(key);}
    OSObject *copyProperty(const OSString *key) const override {if (key && key->isEqualTo(kDictKey)) noteRead(); return IORegistryEntry::copyProperty(key);}
    OSObject *copyProperty(const char *key) const override {if (key && !strcmp(key, kDictKey)) noteRead(); return IORegistryEntry::copyProperty(key);}
protected:
    ~FuxiM2mScaler() override {}
};
OSDefineOperatorMethods(FuxiM2mScaler)

class FuxiM2mClient : public IOUserClient {
    FuxiM2mScaler *service_ = nullptr;
    task_t task_ = TASK_NULL;
    IOLock *lock_ = nullptr;
    Filter *filters_ = nullptr;
    uint32_t next_ = 0;
    mach_port_t port_ = MACH_PORT_NULL;
    bool closed_ = false;
    IOReturn transform(const Transform &t);
    IOReturn setFilter(const FilterArgs &a);
    const uint32_t *findFilter(uint32_t v, uint32_t h);
public:
    class MetaClass : public OSMetaClass {
    public:
        MetaClass() : OSMetaClass("FuxiM2mClient", IOUserClient::metaClass, sizeof(FuxiM2mClient)) {}
        OSObject *alloc() const override {return nullptr;}
    };
    const OSMetaClass *getMetaClass() const override {return gClientMeta;}
    FuxiM2mClient() : IOUserClient(gClientMeta) {gClientMeta->instanceConstructed();}
    static void *operator new(size_t size);
    static void operator delete(void *memory, size_t size);
    bool setup(FuxiM2mScaler *service, task_t task);
    IOReturn clientClose() override;
    void stop(IOService *provider) override;
    void free() override;
    IOReturn registerNotificationPort(mach_port_t port, UInt32 type, io_user_reference_t reference) override;
    IOReturn externalMethod(uint32_t selector, IOExternalMethodArguments *a, IOExternalMethodDispatch *dispatch, OSObject *target, void *reference) override;
protected:
    ~FuxiM2mClient() override {}
};
OSDefineOperatorMethods(FuxiM2mClient)

/* ---- the service ---- */

OSObject *FuxiM2mScaler::surfaceRoot()
{
    if (root_) return root_;
    OSDictionary *matching = OSDictionary::withCapacity(1);
    const OSObject *names[2] = {OSString::withCString("IOCoreSurfaceRoot"), OSString::withCString("IOSurfaceRoot")};
    OSArray *list = names[0] && names[1] ? OSArray::withObjects(names, 2) : nullptr;
    if (matching && list && matching->setObject(gIONameMatchKey, list)) root_ = IOService::waitForMatchingService(matching, 1000000000ull);
    OSSafeReleaseNULL(list);
    OSSafeReleaseNULL(matching);
    for (const OSObject *n : names) if (n) n->release();
    return root_;
}
OSDictionary *FuxiM2mScaler::capabilities()
{
    /* What this backend does. The filter geometry is that of Apple's scaler: FigM2MController builds its coefficients from it. */
    static const struct {const char *key; uint32_t value;} table[] = {
        {"IOSurfaceAcceleratorFilterHorizontalTapsCount", M2mHTaps}, {"IOSurfaceAcceleratorFilterVerticalTapsCount", M2mVTaps},
        {"IOSurfaceAcceleratorFilterHorizontalPhasesCount", M2mPhases}, {"IOSurfaceAcceleratorFilterVerticalPhasesCount", M2mPhases},
        {"IOSurfaceAcceleratorFilterCoefficientsPrePointBits", 4}, {"IOSurfaceAcceleratorFilterCoefficientsPostPointBits", 12},
        {"IOSurfaceAcceleratorCapabilitiesMaxHUpscale", 4}, {"IOSurfaceAcceleratorCapabilitiesMaxVUpscale", 4},
        {"IOSurfaceAcceleratorCapabilitiesMaxHDownscale", 4}, {"IOSurfaceAcceleratorCapabilitiesMaxVDownscale", 4},
        {"IOSurfaceAcceleratorCapabilitiesMaxSourceWidth", 16384}, {"IOSurfaceAcceleratorCapabilitiesMaxSourceHeight", 16384},
        {"IOSurfaceAcceleratorCapabilitiesMaxDestWidth", 16384}, {"IOSurfaceAcceleratorCapabilitiesMaxDestHeight", 16384},
        {"IOSurfaceAcceleratorCapabilitiesMinSourceWidth", 4}, {"IOSurfaceAcceleratorCapabilitiesMinSourceHeight", 4},
        {"IOSurfaceAcceleratorCapabilitiesMinDestWidth", 4}, {"IOSurfaceAcceleratorCapabilitiesMinDestHeight", 4},
        {"IOSurfaceAcceleratorCapabilitiesSymmetricScaling", 0}, {"IOSurfaceAcceleratorCapabilitiesRotation", 1},
        {"IOSurfaceAcceleratorCapabilitiesFractionalDimensions", 0}, {"kSurfaceAcceleratorCapabilitiesHistogram", 0},
        {"IOSurfaceAcceleratorFormatIn2Planes420", 1}, {"IOSurfaceAcceleratorFormatOut2Planes420", 1},
        {"IOSurfaceAcceleratorFormatIn2Planes422", 1}, {"IOSurfaceAcceleratorFormatOut2Planes422", 1},
        {"IOSurfaceAcceleratorFormatIn2Planes444", 1}, {"IOSurfaceAcceleratorFormatOut2Planes444", 1},
        {"IOSurfaceAcceleratorFormatIn2Planes42010", 1}, {"IOSurfaceAcceleratorFormatOut2Planes42010", 1},
        {"IOSurfaceAcceleratorFormatIn2Planes42210", 1}, {"IOSurfaceAcceleratorFormatOut2Planes42210", 1},
        {"IOSurfaceAcceleratorFormatIn2Planes44410", 1}, {"IOSurfaceAcceleratorFormatOut2Planes44410", 1},
        {"IOSurfaceAcceleratorFormatIn2PlanesPacked42010", 1}, {"IOSurfaceAcceleratorFormatOut2PlanesPacked42010", 1},
        {"IOSurfaceAcceleratorFormatIn2PlanesPacked42210", 1}, {"IOSurfaceAcceleratorFormatOut2PlanesPacked42210", 1},
        {"IOSurfaceAcceleratorFormatIn2PlanesPacked44410", 1}, {"IOSurfaceAcceleratorFormatOut2PlanesPacked44410", 1},
        {"IOSurfaceAcceleratorFormatInLumaOnlyL008", 1}, {"IOSurfaceAcceleratorFormatOutLumaOnlyL008", 1},
        {"IOSurfaceAcceleratorFormatInLumaOnlyL016", 1}, {"IOSurfaceAcceleratorFormatOutLumaOnlyL016", 1},
    };
    OSDictionary *d = OSDictionary::withCapacity(sizeof table / sizeof table[0]);
    for (const auto &e : table) {
        OSNumber *n = d ? OSNumber::withNumber(e.value, 32) : nullptr;
        if (!n || !d->setObject(e.key, n)) {OSSafeReleaseNULL(n); OSSafeReleaseNULL(d); return nullptr;}
        n->release();
    }
    return d;
}
bool FuxiM2mScaler::publish()
{
    gate_ = IOLockAlloc();
    lock_ = IOLockAlloc();
    stats_ = IOLockAlloc();
    OSDictionary *caps = capabilities();
    if (!gate_ || !lock_ || !stats_ || !caps) {OSSafeReleaseNULL(caps); return false;}
    setProperty(kDictKey, caps);
    caps->release();
    setName("AppleM2ScalerCSCDriver");
    /* The original sandbox profiles admit the original user client class; this stands in for that verdict (patches/xnu: native_sandbox_grant). */
    setProperty("NativeSandboxGrantProcess", gMode == 2 ? "*" : "cameracaptured");
    if (!attach(IOService::getPlatform())) return false;
    thread_t thread = nullptr;
    if (kernel_thread_start(threadMain, this, &thread) != KERN_SUCCESS) {detach(IOService::getPlatform()); return false;}
    thread_deallocate(thread);
    registerService();
    return true;
}
static bool recent(uint64_t since)
{
    uint64_t ns = 0;
    absolutetime_to_nanoseconds(mach_absolute_time() - since, &ns);
    return ns < 20000000ull;
}
/* VideoToolbox decides once per process whether its pixel transfers use the scaler: it reads the capabilities and opens the service right
 * after, on the same thread (FigRegisterIOSurfacePixelTransferCapabilityOnce). FigM2MController opens first and reads afterwards, so a read
 * that follows an open on its thread is not VideoToolbox's. A refused registration leaves VideoToolbox on the paths it uses without a scaler;
 * an accepted one sends it transfers with colour conversion, which this backend does not do and VideoToolbox does not retry elsewhere. */
void FuxiM2mScaler::noteRead() const
{
    FuxiM2mScaler *self = const_cast<FuxiM2mScaler *>(this);
    IOLockLock(lock_);
    if (opener_ != current_thread() || !recent(openAt_)) {self->reader_ = current_thread(); self->readAt_ = mach_absolute_time();}
    IOLockUnlock(lock_);
}
bool FuxiM2mScaler::refusesVideoToolbox()
{
    IOLockLock(lock_);
    const bool refuse = !gVideoToolbox && reader_ == current_thread() && recent(readAt_);
    if (reader_ == current_thread()) reader_ = nullptr;
    if (!refuse) {opener_ = current_thread(); openAt_ = mach_absolute_time();}
    IOLockUnlock(lock_);
    return refuse;
}
IOReturn FuxiM2mScaler::newUserClient(task_t task, void *security, UInt32 type, OSDictionary *properties, IOUserClient **handler)
{
    if (!handler) return kIOReturnBadArgument;
    *handler = nullptr;
    uint64_t mark = mach_absolute_time();
    char name[20] = {};
    proc_selfname(name, sizeof name);
    if (type) return kIOReturnUnsupported;
    if (gMode != 2 && strncmp(name, "cameracaptured", sizeof name)) return kIOReturnNotPermitted;
    if (refusesVideoToolbox()) {
        IOLog("[m2m] %s: VideoToolbox registration refused (m2m-vt=0)\n", name);
        return kIOReturnNotPermitted;
    }
    FuxiM2mClient *client = new FuxiM2mClient;
    if (!client) return kIOReturnNoMemory;
    if (!client->initWithTask(task, security, type, properties) || !client->setup(this, task) || !client->attach(this)) {client->release(); return kIOReturnNoResources;}
    if (!client->start(this)) {client->detach(this); client->release(); return kIOReturnNoResources;}
    IOLockLock(lock_);
    ++clients_; idle_ = false;
    IOLockUnlock(lock_);
    const uint32_t us = lap(&mark);
    IOLockLock(stats_);
    const bool log = ++opened_ <= 8;
    openSum_ += us;
    if (us > peak_[OpenClient]) peak_[OpenClient] = us;
    IOLockUnlock(stats_);
    if (log) IOLog("[m2m] opened by %s\n", name);
    *handler = client;
    return kIOReturnSuccess;
}
void FuxiM2mScaler::clientClosed()
{
    IOLockLock(lock_);
    if (clients_ && !--clients_) {idle_ = true; IOLockWakeup(lock_, &request_, false);}
    IOLockUnlock(lock_);
}
IOReturn FuxiM2mScaler::submit(Request &r)
{
    uint64_t mark = mach_absolute_time();
    IOLockLock(gate_);
    r.us[Queue] = lap(&mark);
    IOLockLock(lock_);
    request_ = &r;
    IOLockWakeup(lock_, &request_, false);
    while (!r.done) IOLockSleep(lock_, &r, THREAD_UNINT);
    IOLockUnlock(lock_);
    IOLockUnlock(gate_);
    return r.status;
}
void FuxiM2mScaler::work()
{
    thread_set_thread_name(current_thread(), "m2m-scaler");
    uint64_t usedAt = 0;
    for (;;) {
        if (gpu_.live) (void)gpu_.trim(kIdleNs);
        IOLockLock(lock_);
        const bool keep = idle_ && gLinger && !passed(usedAt, kLingerNs);
        if (!request_ && (!idle_ || keep)) {
            if (keep || gpu_.live) {
                uint64_t deadline = 0;
                clock_interval_to_deadline(500, 1000000, &deadline);
                (void)IOLockSleepDeadline(lock_, &request_, deadline, THREAD_UNINT);
            } else IOLockSleep(lock_, &request_, THREAD_UNINT);
            IOLockUnlock(lock_);
            continue;
        }
        Request *r = request_;
        request_ = nullptr;
        const bool closing = !r && idle_;
        idle_ = r ? idle_ : false;
        IOLockUnlock(lock_);
        if (closing) {gpu_.close(); continue;}
        r->status = perform(*r);
        usedAt = mach_absolute_time();
        IOLockLock(lock_);
        r->done = true;
        IOLockWakeup(lock_, r, true);
        IOLockUnlock(lock_);
    }
}
/* The planes of a surface whose first byte the GPU sees at `gpu`; false when they do not lie inside it. */
bool FuxiM2mScaler::describe(OSObject *surface, const M2mFormat &f, uint64_t bytes, uint64_t gpu, M2mSurface *out)
{
    const uint64_t w = native_legacy_surface_width(surface), h = native_legacy_surface_height(surface);
    if (!w || !h || w > 16384 || h > 16384) return false;
    out->width = uint32_t(w); out->height = uint32_t(h);
    const bool planar = native_legacy_surface_planes(surface) >= f.planes && fuxi_surface_plane_stride(surface, 0);
    if (!planar && f.planes > 1) return false;
    for (uint32_t p = 0; p < f.planes; ++p) {
        const uint64_t offset = planar ? fuxi_surface_plane_offset(surface, p) : 0, stride = planar ? fuxi_surface_plane_stride(surface, p) : native_legacy_surface_stride(surface);
        const uint64_t pw = planar ? fuxi_surface_plane_width(surface, p) : w, ph = planar ? fuxi_surface_plane_height(surface, p) : h;
        if (!pw || !ph || pw > 16384 || ph > 16384 || m2mRowBytes(f, p, uint32_t(pw)) > stride || stride > 0x40000 || ((offset | stride) & 3) || offset > bytes || stride * ph > bytes - offset) return false;
        out->plane[p] = {gpu + offset, uint32_t(stride), uint32_t(pw), uint32_t(ph)};
    }
    return true;
}
IOReturn FuxiM2mScaler::perform(Request &r)
{
    const Transform &t = *r.t;
    M2mJob j{};
    j.format = r.format; j.from = r.from;
    j.sx = t.sx; j.sy = t.sy; j.sw = t.sw; j.sh = t.sh; j.dx = t.dx; j.dy = t.dy; j.dw = t.dw; j.dh = t.dh;
    j.transform = uint32_t(t.flags & kTransformBits);
    j.fill = t.flags & kWriteOnly;
    for (unsigned i = 0; i < 4; ++i) j.fillValue[i] = t.fill[i];
    j.filter = r.filter;
    IOMemoryDescriptor *src = j.fill ? nullptr : native_legacy_surface_descriptor(r.src), *dst = native_legacy_surface_descriptor(r.dst);
    if ((!j.fill && !src) || !dst) return kIOReturnBadArgument;
    if ((src && !describe(r.src, *j.from, src->getLength(), 0, &j.src)) || !describe(r.dst, *j.format, dst->getLength(), 0, &j.dst) || !m2mCheck(j)) return kIOReturnUnsupported;
    uint64_t mark = mach_absolute_time();
    IOReturn s = gpu_.open();
    r.us[Connect] = lap(&mark);
    if (s) return s;
    Gpu::Import from{}, to{};
    if (src) s = gpu_.import(src, false, &from, &r.us[Writers]);
    if (!s) s = gpu_.import(dst, true, &to, &r.us[Writers]);
    const uint32_t imported = lap(&mark);
    r.us[Import] = imported > r.us[Writers] ? imported - r.us[Writers] : 0;
    if (!s) {
        for (unsigned p = 0; p < j.format->planes; ++p) {j.src.plane[p].gpu += from.iova; j.dst.plane[p].gpu += to.iova;}
        s = gpu_.run(j, src ? &from : nullptr, to, r.us);
    }
    mark = mach_absolute_time();
    const bool toFreed = gpu_.drop(&to), fromFreed = gpu_.drop(&from), freed = toFreed && fromFreed;
    r.us[Free] = lap(&mark);
    /* After a failure of the GPU's (a timeout, a lost address space) the connection starts over; its close waits for the work. A surface the GPU
     * may still write keeps its reference for good, which only happens once: the scaler is off from then on. */
    if (!freed || s == kIOReturnTimeout || s == kIOReturnNotReady || s == kIOReturnAborted) gpu_.close();
    if (gpu_.dead) {if (r.src) r.src->retain(); r.dst->retain();}
    return s;
}
void FuxiM2mScaler::count(const Request &r, IOReturn status, uint32_t from, uint32_t to)
{
    static constexpr uint16_t mhz[9] = {0, 220, 295, 348, 401, 475, 550, 615, 680};    /* the governor's levels (GpuDcvsPolicy.h) */
    const Transform &t = *r.t;
    const uint32_t level = &native_gpu_dcvs ? native_gpu_dcvs[1] : 0, us = r.us[Total];
    const uint32_t shape[7] = {from, to, uint32_t(t.sw >> 16), uint32_t(t.sh >> 16), t.dw, t.dh, uint32_t(t.flags & (kTransformBits | kCustomFilter)) | (t.flags & kWriteOnly ? 0x100u : 0u)};
    const uint64_t now = mach_absolute_time();
    IOLockLock(stats_);
    const uint32_t done = ++(status ? failures_ : transforms_);
    lastStatus_ = uint32_t(status);
    if (!status) {
        ++now_.count;
        now_.mhz += level < 9 ? mhz[level] : 0;
        for (unsigned i = 0; i < OpenClient; ++i) {
            now_.sum[i] += r.us[i];
            if (r.us[i] > now_.max[i]) now_.max[i] = r.us[i];
            if (r.us[i] > peak_[i]) peak_[i] = r.us[i];
        }
        if (now_.count == kWindow) {last_ = now_; now_ = Window{};}
    }
    Kind *k = nullptr;
    for (Kind &i : kinds_) if (!(i.count | i.failures) || !memcmp(&i.from, shape, sizeof shape)) {k = &i; break;}
    if (k) {
        memcpy(&k->from, shape, sizeof shape);
        if (status) ++k->failures;
        else {++k->count; k->us += us; k->gpuUs += r.us[Gpu_]; if (us > k->maxUs) k->maxUs = us;}
    } else ++unlisted_;
    const bool log = status ? done <= 64 : done <= 32, show = !shownAt_ || microseconds(shownAt_, now) >= 500000;
    if (show) shownAt_ = now;
    IOLockUnlock(stats_);
    if (show) this->show();
    if (log) IOLog("[m2m] %c%c%c%c %u.%ux%u.%u @%u,%u -> %c%c%c%c %ux%u @%u,%u flags 0x%llx: 0x%x, %u us (queue %u connect %u import %u writers %u submit %u wait %u gpu %u free %u)\n",
                   letter(from, 0), letter(from, 1), letter(from, 2), letter(from, 3), uint32_t(t.sw >> 16), uint32_t(t.sw & 0xffff), uint32_t(t.sh >> 16), uint32_t(t.sh & 0xffff),
                   uint32_t(t.sx >> 16), uint32_t(t.sy >> 16), letter(to, 0), letter(to, 1), letter(to, 2), letter(to, 3), t.dw, t.dh, t.dx, t.dy, t.flags, uint32_t(status), us,
                   r.us[Queue], r.us[Connect], r.us[Import], r.us[Writers], r.us[Submit], r.us[Wait], r.us[Gpu_], r.us[Free]);
}
/* The counters as properties:
 *   M2mStages       by stage, in microseconds: average and longest of the last 256 transforms, longest since boot
 *   M2mKinds        by format, sizes and flags (1 vertical flip, 2 horizontal flip, 4 rotation, 64 the client's filter, 256 fill): count,
 *                   failures, average and longest time, average GPU time */
void FuxiM2mScaler::show()
{
    char line[160];
    OSDictionary *stages = OSDictionary::withCapacity(Stages);
    OSArray *kinds = OSArray::withCapacity(kKinds);
    if (!stages || !kinds) {OSSafeReleaseNULL(stages); OSSafeReleaseNULL(kinds); return;}
    IOLockLock(stats_);
    const Window &w = last_.count ? last_ : now_;
    for (unsigned i = 0; i < Stages; ++i) {
        const bool open = i == OpenClient;
        const uint32_t n = open ? opened_ : w.count;
        snprintf(line, sizeof line, "avg %u max %u peak %u", n ? uint32_t((open ? openSum_ : w.sum[i]) / n) : 0, open ? peak_[i] : w.max[i], peak_[i]);
        if (OSString *v = OSString::withCString(line)) {(void)stages->setObject(kStageNames[i], v); v->release();}
    }
    for (const Kind &k : kinds_) {
        if (!(k.count | k.failures)) break;
        const uint32_t n = k.count ? k.count : 1, f = k.from, d = k.format;
        snprintf(line, sizeof line, "%c%c%c%c %ux%u->%c%c%c%c %ux%u f%u n %u fail %u avg %u max %u gpu %u", letter(f, 0), letter(f, 1), letter(f, 2), letter(f, 3), k.sw, k.sh,
                 letter(d, 0), letter(d, 1), letter(d, 2), letter(d, 3), k.dw, k.dh, k.flags,
                 k.count, k.failures, uint32_t(k.us / n), k.maxUs, uint32_t(k.gpuUs / n));
        if (OSString *v = OSString::withCString(line)) {(void)kinds->setObject(v); v->release();}
    }
    snprintf(line, sizeof line, "hits %u misses %u live %u MiB %u", gpu_.hits, gpu_.misses, gpu_.live, uint32_t(gpu_.bytes >> 20));
    const uint32_t numbers[] = {transforms_, failures_, lastStatus_, peak_[Total], opened_, w.count ? uint32_t(w.mhz / w.count) : 0, unlisted_};
    IOLockUnlock(stats_);
    static constexpr const char *names[] = {"M2mTransforms", "M2mFailures", "M2mLastStatus", "M2mMaxMicroseconds", "M2mClientOpens", "M2mGpuMHz", "M2mKindsUnlisted"};
    for (unsigned i = 0; i < sizeof numbers / sizeof numbers[0]; ++i) setProperty(names[i], numbers[i], 32);
    if (gCache) setProperty("M2mSurfaces", line);
    setProperty("M2mStages", stages);
    setProperty("M2mKinds", kinds);
    stages->release();
    kinds->release();
}

/* ---- a client ---- */

bool FuxiM2mClient::setup(FuxiM2mScaler *service, task_t task)
{
    service_ = service; task_ = task;
    lock_ = IOLockAlloc();
    filters_ = IONewZeroData(Filter, kFilters);
    return lock_ && filters_;
}
void FuxiM2mClient::free()
{
    if (port_) {releaseNotificationPort(port_); port_ = MACH_PORT_NULL;}
    if (filters_) IODeleteData(filters_, Filter, kFilters);
    if (lock_) IOLockFree(lock_);
    IOUserClient::free();
}
IOReturn FuxiM2mClient::clientClose() {terminate(); return kIOReturnSuccess;}
void FuxiM2mClient::stop(IOService *provider)
{
    /* externalMethod runs with the client retained and, on this path, no longer entered: IOKit stops an inactive client after its calls. */
    IOLockLock(lock_);
    const bool first = !closed_;
    closed_ = true;
    IOLockUnlock(lock_);
    if (first) service_->clientClosed();
    IOUserClient::stop(provider);
}
IOReturn FuxiM2mClient::registerNotificationPort(mach_port_t port, UInt32, io_user_reference_t)
{
    IOLockLock(lock_);
    const mach_port_t old = port_;
    port_ = port;
    IOLockUnlock(lock_);
    if (old) releaseNotificationPort(old);
    return kIOReturnSuccess;
}
/* Coefficients by the ratios they were made for, as the original keeps them; the oldest gives way. Under lock_. */
const uint32_t *FuxiM2mClient::findFilter(uint32_t v, uint32_t h)
{
    Filter *best = nullptr;
    for (uint32_t i = 0; i < kFilters; ++i) {
        Filter &f = filters_[i];
        if (f.used && distance(f.v, v) <= v / 64 && distance(f.h, h) <= h / 64 && (!best || distance(f.v, v) + distance(f.h, h) < distance(best->v, v) + distance(best->h, h))) best = &f;
    }
    return best ? best->c : nullptr;
}
IOReturn FuxiM2mClient::setFilter(const FilterArgs &a)
{
    if (a.vTaps != M2mVTaps || a.vPhases != M2mPhases || a.hTaps != M2mHTaps || a.hPhases != M2mPhases || !a.vRatio || !a.hRatio) return kIOReturnBadArgument;
    Filter *in = IONewData(Filter, 1);
    if (!in) return kIOReturnNoMemory;
    IOReturn s = copyin(a.coefficients, in->c, sizeof in->c) ? kIOReturnVMError : kIOReturnSuccess;
    if (!s) {
        IOLockLock(lock_);
        Filter *to = nullptr;
        for (uint32_t i = 0; i < kFilters && !to; ++i) if (filters_[i].used && filters_[i].v == a.vRatio && filters_[i].h == a.hRatio) to = &filters_[i];
        if (!to) to = &filters_[next_++ % kFilters];
        memcpy(to->c, in->c, sizeof to->c);
        to->v = a.vRatio; to->h = a.hRatio; to->used = 1;
        IOLockUnlock(lock_);
    }
    IODeleteData(in, Filter, 1);
    return s;
}
IOReturn FuxiM2mClient::transform(const Transform &t)
{
    const uint64_t began = mach_absolute_time();
    const bool fill = t.flags & kWriteOnly;
    if (t.flags & ~(kTransformBits | kCustomFilter | kWriteOnly | kHints)) return kIOReturnUnsupported;
    if (t.srcEvent || t.dstEvent) return kIOReturnUnsupported;
    for (const auto &c : t.comm) if (c.type || c.outType) return kIOReturnUnsupported;
    if (!t.dst || (!fill && (!t.src || t.src == t.dst))) return kIOReturnBadArgument;
    OSObject *root = service_->surfaceRoot();
    if (!root) return kIOReturnNotReady;
    OSObject *dst = native_legacy_surface_lookup(root, t.dst, task_), *src = fill || !dst ? nullptr : native_legacy_surface_lookup(root, t.src, task_);
    IOReturn s = dst && (fill || src) ? kIOReturnSuccess : kIOReturnBadArgument;
    const uint32_t cc = dst ? native_legacy_surface_format(dst) : 0, sc = src ? native_legacy_surface_format(src) : cc;
    const M2mFormat *format = m2mFormat(cc), *from = m2mFormat(sc);
    if (!s && (!format || !from || (!m2mSameSamples(*format, *from) && !gConvert))) s = kIOReturnUnsupported;
    if (!s && src && gConvert && !sameColours(colourOf(src), colourOf(dst))) s = kIOReturnUnsupported;
    Request r{&t, format, from, src, dst, nullptr, kIOReturnSuccess, {}, false};
    uint32_t *filter = nullptr;
    if (!s && !fill && (t.flags & kCustomFilter)) {
        filter = IONewData(uint32_t, M2mFilterWords);
        const uint64_t w = t.sw >> 16, h = t.sh >> 16;
        IOLockLock(lock_);
        const uint32_t *found = filter && w && h ? findFilter(uint32_t((uint64_t(t.dh) << 15) / h), uint32_t((uint64_t(t.dw) << 15) / w)) : nullptr;
        if (found) memcpy(filter, found, M2mFilterWords * sizeof(uint32_t));
        IOLockUnlock(lock_);
        if (!filter) s = kIOReturnNoMemory;
        else if (!found) s = kIOReturnNotFound;   /* the filter was never set for this ratio */
        r.filter = filter;
    }
    r.us[Lookup] = microseconds(began, mach_absolute_time());
    if (!s) s = service_->submit(r);
    r.us[Total] = microseconds(began, mach_absolute_time());
    service_->count(r, s, sc, cc);
    if (filter) IODeleteData(filter, uint32_t, M2mFilterWords);
    OSSafeReleaseNULL(src);
    OSSafeReleaseNULL(dst);
    return s;
}
IOReturn FuxiM2mClient::externalMethod(uint32_t selector, IOExternalMethodArguments *a, IOExternalMethodDispatch *, OSObject *, void *)
{
    if (!a || closed_) return kIOReturnBadArgument;
    const auto takes = [a](size_t bytes) {return a->structureInput && a->structureInputSize == bytes;};
    switch (selector) {
    case 1: {
        if (!takes(sizeof(Transform))) return kIOReturnBadArgument;
        Transform *t = IONewData(Transform, 1);
        if (!t) return kIOReturnNoMemory;
        memcpy(t, a->structureInput, sizeof *t);
        const IOReturn s = transform(*t);
        /* An asynchronous request has completed by the time it returns; its completion goes to the port the client registered, if any. */
        if (!s && t->callback && !(t->flags & 0x400)) {
            IOLockLock(lock_);
            if (port_) {
                OSAsyncReference64 to{};
                io_user_reference_t argument = t->argument;
                setAsyncReference64(to, port_, t->callback, t->refcon, task_);
                (void)sendAsyncResult64(to, kIOReturnSuccess, &argument, 1);
            }
            IOLockUnlock(lock_);
        }
        IODeleteData(t, Transform, 1);
        return s;
    }
    case 2:   /* abort transfers */
    case 3:   /* abort captures */
        return kIOReturnSuccess;   /* a transform ends before its call returns */
    case 4: {
        if (!takes(sizeof(FilterArgs))) return kIOReturnBadArgument;
        FilterArgs f;
        memcpy(&f, a->structureInput, sizeof f);
        return setFilter(f);
    }
    case 5:
        if (!a->scalarOutput || a->scalarOutputCount < 1) return kIOReturnBadArgument;
        a->scalarOutput[0] = 1;
        a->scalarOutputCount = 1;
        return kIOReturnSuccess;
    case 10:  /* priority band and duty cycle: every request takes the normal GPU priority */
        return takes(0x18) && *static_cast<const uint32_t *>(a->structureInput) < 4 ? kIOReturnSuccess : kIOReturnBadArgument;
    default:
        return kIOReturnUnsupported;
    }
}

/* Called once, before launchd: registers the two classes and publishes the service. The metaclasses are built here and not by static
 * constructors, because the service's parent is only known at run time. */
void fuxi_m2m_probe(void)
{
    PE_parse_boot_argn("m2m", &gMode, sizeof gMode);
    PE_parse_boot_argn("m2m-vt", &gVideoToolbox, sizeof gVideoToolbox);
    PE_parse_boot_argn("m2m-linger", &gLinger, sizeof gLinger);
    PE_parse_boot_argn("m2m-cache", &gCache, sizeof gCache);
    PE_parse_boot_argn("m2m-fence", &gFence, sizeof gFence);
    PE_parse_boot_argn("m2m-coherent", &gCoherent, sizeof gCoherent);
    PE_parse_boot_argn("m2m-convert", &gConvert, sizeof gConvert);
    if (gMode != 1 && gMode != 2) return;
    const OSSymbol *name = OSSymbol::withCString("AppleM2ScalerCSCDriver");
    const OSMetaClass *parent = name ? OSMetaClass::getMetaClassWithName(name) : nullptr;
    OSSafeReleaseNULL(name);
    if (!parent) {IOLog("[m2m] the original scaler class is not loaded; not published\n"); return;}
    void *handle = OSMetaClass::preModLoad(g_kernel_kmod_info.name);
    if (!handle) {IOLog("[m2m] class registration refused\n"); return;}
    alignas(FuxiM2mScaler::MetaClass) static uint8_t service[sizeof(FuxiM2mScaler::MetaClass)];
    alignas(FuxiM2mClient::MetaClass) static uint8_t client[sizeof(FuxiM2mClient::MetaClass)];
    gServiceMeta = ::new (static_cast<void *>(service)) FuxiM2mScaler::MetaClass(parent);
    gClientMeta = ::new (static_cast<void *>(client)) FuxiM2mClient::MetaClass();
    const OSReturn registered = OSMetaClass::postModLoad(handle);
    if (registered) {IOLog("[m2m] class registration failed 0x%x\n", registered); return;}
    FuxiM2mScaler *scaler = new FuxiM2mScaler;
    const bool ok = scaler && scaler->init() && scaler->publish();
    IOLog("[m2m] service %s (m2m=%u m2m-vt=%u linger=%u cache=%u fence=%u coherent=%u convert=%u)\n", ok ? "published" : "not published", gMode, gVideoToolbox, gLinger, gCache, gFence, gCoherent, gConvert);
}
