#pragma once

#include <algorithm>
#include <cstdint>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace neuroscorpion {

static constexpr uint32_t CTRL_MAGIC = 0x4E534354u; // "NSCT"
static constexpr uint32_t CTRL_VERSION = 1u;

#pragma pack(push, 1)
struct ShmControlBlock {
    uint32_t magic;
    uint32_t version;
    uint32_t enabled;        // 0 = bypass, 1 = active intervention
    uint32_t total_layers;
    uint64_t seq;
    float region_gain[4];    // R1..R4 multiplier (default 1.0)
    float region_clamp[4];   // R1..R4 abs ceiling (0.0 = disabled)
    float region_bias[4];    // R1..R4 additive steering offset (default 0.0)
};
#pragma pack(pop)

static_assert(sizeof(ShmControlBlock) == 72, "ShmControlBlock must be 72 bytes");

class ShmControlReader {
public:
    bool try_attach(const char * path = "/dev/shm/neuroscorpion_control") {
        if (ctrl_) return true;
        struct stat st {};
        if (::stat(path, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(ShmControlBlock))) {
            return false;
        }
        fd_ = ::open(path, O_RDONLY);
        if (fd_ < 0) return false;
        void * ptr = ::mmap(nullptr, sizeof(ShmControlBlock), PROT_READ, MAP_SHARED, fd_, 0);
        if (ptr == MAP_FAILED) {
            ::close(fd_);
            fd_ = -1;
            return false;
        }
        auto * candidate = reinterpret_cast<const ShmControlBlock *>(ptr);
        if (candidate->magic != CTRL_MAGIC) {
            ::munmap(ptr, sizeof(ShmControlBlock));
            ::close(fd_);
            fd_ = -1;
            return false;
        }
        ctrl_ = candidate;
        return true;
    }

    const ShmControlBlock * get() {
        if (!ctrl_) try_attach();
        return ctrl_;
    }

    ~ShmControlReader() {
        if (ctrl_) ::munmap(const_cast<ShmControlBlock *>(ctrl_), sizeof(ShmControlBlock));
        if (fd_ >= 0) ::close(fd_);
    }

private:
    int fd_ = -1;
    const ShmControlBlock * ctrl_ = nullptr;
};

inline uint32_t region_index_for_layer(uint32_t layer_idx, uint32_t total_layers) {
    const float depth = total_layers > 0 ? static_cast<float>(layer_idx) / static_cast<float>(total_layers) : 0.0f;
    if (depth < 0.15f) return 0u; // R1_LEXICAL
    if (depth < 0.45f) return 1u; // R2_COMMON_SENSE
    if (depth < 0.80f) return 2u; // R3_LOGIC_BANKS
    return 3u;                    // R4_SYNTHESIS
}

} // namespace neuroscorpion
EOFcd ~/projects/NeuroScorpion

cat << 'EOF' > neuroscorpion/proxy/neuroscorpion_control.hpp
#pragma once

#include <algorithm>
#include <cstdint>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace neuroscorpion {

static constexpr uint32_t CTRL_MAGIC = 0x4E534354u; // "NSCT"
static constexpr uint32_t CTRL_VERSION = 1u;

#pragma pack(push, 1)
struct ShmControlBlock {
    uint32_t magic;
    uint32_t version;
    uint32_t enabled;        // 0 = bypass, 1 = active intervention
    uint32_t total_layers;
    uint64_t seq;
    float region_gain[4];    // R1..R4 multiplier (default 1.0)
    float region_clamp[4];   // R1..R4 abs ceiling (0.0 = disabled)
    float region_bias[4];    // R1..R4 additive steering offset (default 0.0)
};
#pragma pack(pop)

static_assert(sizeof(ShmControlBlock) == 72, "ShmControlBlock must be 72 bytes");

class ShmControlReader {
public:
    bool try_attach(const char * path = "/dev/shm/neuroscorpion_control") {
        if (ctrl_) return true;
        struct stat st {};
        if (::stat(path, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(ShmControlBlock))) {
            return false;
        }
        fd_ = ::open(path, O_RDONLY);
        if (fd_ < 0) return false;
        void * ptr = ::mmap(nullptr, sizeof(ShmControlBlock), PROT_READ, MAP_SHARED, fd_, 0);
        if (ptr == MAP_FAILED) {
            ::close(fd_);
            fd_ = -1;
            return false;
        }
        auto * candidate = reinterpret_cast<const ShmControlBlock *>(ptr);
        if (candidate->magic != CTRL_MAGIC) {
            ::munmap(ptr, sizeof(ShmControlBlock));
            ::close(fd_);
            fd_ = -1;
            return false;
        }
        ctrl_ = candidate;
        return true;
    }

    const ShmControlBlock * get() {
        if (!ctrl_) try_attach();
        return ctrl_;
    }

    ~ShmControlReader() {
        if (ctrl_) ::munmap(const_cast<ShmControlBlock *>(ctrl_), sizeof(ShmControlBlock));
        if (fd_ >= 0) ::close(fd_);
    }

private:
    int fd_ = -1;
    const ShmControlBlock * ctrl_ = nullptr;
};

inline uint32_t region_index_for_layer(uint32_t layer_idx, uint32_t total_layers) {
    const float depth = total_layers > 0 ? static_cast<float>(layer_idx) / static_cast<float>(total_layers) : 0.0f;
    if (depth < 0.15f) return 0u; // R1_LEXICAL
    if (depth < 0.45f) return 1u; // R2_COMMON_SENSE
    if (depth < 0.80f) return 2u; // R3_LOGIC_BANKS
    return 3u;                    // R4_SYNTHESIS
}

} // namespace neuroscorpion
