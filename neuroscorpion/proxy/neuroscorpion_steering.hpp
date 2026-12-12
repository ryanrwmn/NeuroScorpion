#pragma once

#include <cstdint>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace neuroscorpion {

static constexpr uint32_t STEER_MAGIC = 0x4E535354u; // "NSST"
static constexpr uint32_t STEER_VERSION = 1u;

#pragma pack(push, 1)
struct ShmSteeringHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t enabled;       // 0 = bypass, 1 = active
    uint32_t n_layers;
    uint32_t n_embd;
    float    alpha;         // global steering strength multiplier
    uint64_t seq;
    uint32_t reserved[8];   // pad to 64 bytes
};
#pragma pack(pop)

static_assert(sizeof(ShmSteeringHeader) == 64, "ShmSteeringHeader must be 64 bytes");

class ShmSteeringReader {
public:
    bool try_attach(const char * path = "/dev/shm/neuroscorpion_steering") {
        struct stat st {};
        if (::stat(path, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(ShmSteeringHeader))) {
            return false;
        }
        const size_t file_size = static_cast<size_t>(st.st_size);
        if (base_ && mapped_size_ == file_size) {
            return true;
        }
        detach();

        fd_ = ::open(path, O_RDONLY);
        if (fd_ < 0) return false;

        void * ptr = ::mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd_, 0);
        if (ptr == MAP_FAILED) {
            ::close(fd_);
            fd_ = -1;
            return false;
        }

        auto * hdr = reinterpret_cast<const ShmSteeringHeader *>(ptr);
        const size_t required = sizeof(ShmSteeringHeader) +
            static_cast<size_t>(hdr->n_layers) * static_cast<size_t>(hdr->n_embd) * sizeof(float);

        if (hdr->magic != STEER_MAGIC || hdr->version != STEER_VERSION || file_size < required) {
            ::munmap(ptr, file_size);
            ::close(fd_);
            fd_ = -1;
            return false;
        }

        base_ = ptr;
        mapped_size_ = file_size;
        return true;
    }

    // Returns true if vec was modified in-place
    bool apply(uint32_t layer_idx, float * vec, size_t n_embd) {
        if (!base_ && !try_attach()) return false;
        const auto * hdr = reinterpret_cast<const ShmSteeringHeader *>(base_);
        if (__atomic_load_n(&hdr->enabled, __ATOMIC_ACQUIRE) != 1u) return false;
        if (layer_idx >= hdr->n_layers || n_embd != hdr->n_embd) return false;

        const float alpha = hdr->alpha;
        if (alpha == 0.0f) return false;

        const float * table = reinterpret_cast<const float *>(
            reinterpret_cast<const uint8_t *>(base_) + sizeof(ShmSteeringHeader)
        );
        const float * delta = table + static_cast<size_t>(layer_idx) * n_embd;

        for (size_t i = 0; i < n_embd; ++i) {
            vec[i] += alpha * delta[i];
        }
        return true;
    }

    void detach() {
        if (base_) {
            ::munmap(base_, mapped_size_);
            base_ = nullptr;
            mapped_size_ = 0;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    ~ShmSteeringReader() {
        detach();
    }

private:
    int fd_ = -1;
    void * base_ = nullptr;
    size_t mapped_size_ = 0;
};

} // namespace neuroscorpion
