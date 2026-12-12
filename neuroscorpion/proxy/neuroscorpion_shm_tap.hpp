#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace neuroscorpion {

static constexpr uint32_t SHM_MAGIC = 0x4E534350u; // "NSCP"
static constexpr uint32_t SHM_VERSION = 1u;
static constexpr uint32_t RING_CAPACITY = 256u;

#pragma pack(push, 1)
struct ShmHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t write_idx;
    uint32_t total_layers;
    uint32_t reserved;
};

struct ShmSlot {
    uint64_t step;
    uint32_t layer_idx;
    float l2_energy;
    float max_abs;
    uint32_t n_experts;
    int32_t expert_ids[8];
    float expert_weights[8];
};

struct ShmRingBuffer {
    ShmHeader header;
    ShmSlot slots[RING_CAPACITY];
};
#pragma pack(pop)

static_assert(sizeof(ShmHeader) == 24, "ShmHeader must be 24 bytes");
static_assert(sizeof(ShmSlot) == 88, "ShmSlot must be 88 bytes");

class ShmTapWriter {
public:
    bool init(uint32_t total_layers, const char * path = "/dev/shm/neuroscorpion_telemetry") {
        fd_ = ::open(path, O_CREAT | O_RDWR, 0666);
        if (fd_ < 0) return false;
        if (::ftruncate(fd_, sizeof(ShmRingBuffer)) != 0) return false;
        void * ptr = ::mmap(nullptr, sizeof(ShmRingBuffer), PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (ptr == MAP_FAILED) return false;
        ring_ = reinterpret_cast<ShmRingBuffer *>(ptr);
        ring_->header.magic = SHM_MAGIC;
        ring_->header.version = SHM_VERSION;
        ring_->header.write_idx = 0;
        ring_->header.total_layers = total_layers;
        ring_->header.reserved = 0;
        return true;
    }

    void push(uint64_t step, uint32_t layer_idx, float l2_energy, float max_abs,
              const int32_t * experts = nullptr, const float * weights = nullptr, uint32_t n_exp = 0) {
        if (!ring_) return;
        const uint64_t idx = ring_->header.write_idx;
        ShmSlot & slot = ring_->slots[idx % RING_CAPACITY];
        slot.step = step;
        slot.layer_idx = layer_idx;
        slot.l2_energy = l2_energy;
        slot.max_abs = max_abs;
        slot.n_experts = n_exp > 8 ? 8 : n_exp;
        std::memset(slot.expert_ids, 0, sizeof(slot.expert_ids));
        std::memset(slot.expert_weights, 0, sizeof(slot.expert_weights));
        if (experts && slot.n_experts > 0) {
            std::memcpy(slot.expert_ids, experts, slot.n_experts * sizeof(int32_t));
        }
        if (weights && slot.n_experts > 0) {
            std::memcpy(slot.expert_weights, weights, slot.n_experts * sizeof(float));
        }
        __atomic_store_n(&ring_->header.write_idx, idx + 1, __ATOMIC_RELEASE);
    }

    ~ShmTapWriter() {
        if (ring_) ::munmap(ring_, sizeof(ShmRingBuffer));
        if (fd_ >= 0) ::close(fd_);
    }

private:
    int fd_ = -1;
    ShmRingBuffer * ring_ = nullptr;
};

} // namespace neuroscorpion
