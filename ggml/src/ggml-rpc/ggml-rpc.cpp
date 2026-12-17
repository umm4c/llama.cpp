#include "ggml-rpc.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-backend-timing.h"
#include "ggml-cpp.h"
#include "transport.h"

#include <array>
#include <cinttypes>
#include <charconv>
#include <limits>
#include <optional>
#include <string_view>
#include <string>
#include <vector>
#include <queue>
#include <condition_variable>
#include <future>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <algorithm>
#include <atomic>
#include <thread>
#include <chrono>

static const char * RPC_DEBUG = std::getenv("GGML_RPC_DEBUG");

#define LOG_DBG(...) \
    do { if (RPC_DEBUG) GGML_LOG_DEBUG(__VA_ARGS__); } while (0)


namespace fs = std::filesystem;

// macro for nicer error messages on server crash
#define RPC_STATUS_ASSERT(x) if (!(x)) GGML_ABORT("Remote RPC server crashed or returned malformed response")

// all RPC structures must be packed
#pragma pack(push, 1)
// ggml_tensor is serialized into rpc_tensor
struct rpc_tensor {
    uint64_t id;
    uint32_t type;
    uint64_t buffer;
    uint32_t ne[GGML_MAX_DIMS];
    uint32_t nb[GGML_MAX_DIMS];
    uint32_t op;
    int32_t  op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    int32_t  flags;
    uint64_t src[GGML_MAX_SRC];
    uint64_t view_src;
    uint64_t view_offs;
    uint64_t data;
    char name[GGML_MAX_NAME];

    int32_t use_count;
};

static_assert(sizeof(rpc_tensor) % 8 == 0, "rpc_tensor size must be multiple of 8");

// RPC commands
enum rpc_cmd {
    RPC_CMD_ALLOC_BUFFER = 0,
    RPC_CMD_GET_ALIGNMENT,
    RPC_CMD_GET_MAX_SIZE,
    RPC_CMD_BUFFER_GET_BASE,
    RPC_CMD_FREE_BUFFER,
    RPC_CMD_BUFFER_CLEAR,
    RPC_CMD_SET_TENSOR,
    RPC_CMD_SET_TENSOR_HASH,
    RPC_CMD_GET_TENSOR,
    RPC_CMD_COPY_TENSOR,
    RPC_CMD_GRAPH_COMPUTE,
    RPC_CMD_GET_DEVICE_MEMORY,
    RPC_CMD_INIT_TENSOR,
    RPC_CMD_GET_ALLOC_SIZE,
    RPC_CMD_HELLO,
    RPC_CMD_DEVICE_COUNT,
    RPC_CMD_GRAPH_RECOMPUTE,
    RPC_CMD_MEMSET_TENSOR,
    RPC_CMD_NONE,
    RPC_CMD_PROFILE_BEGIN,
    RPC_CMD_PROFILE_END,
    RPC_CMD_SET_TENSOR_NO_CACHE,
    RPC_CMD_TIMING_BEGIN,
    RPC_CMD_TIMING_FINISH,
    RPC_CMD_ACQUIRE_WEIGHTS,
    RPC_CMD_PUBLISH_WEIGHTS,
    RPC_CMD_GET_TENSOR_BATCH, // 26
    RPC_CMD_GRAPH_CACHE_STORE, // 27
    RPC_CMD_GRAPH_CACHE_RUN, // 28
    RPC_CMD_GET_ALLOC_POLICY, // 29
    RPC_CMD_SET_MASK_PREFIX, // 30
    RPC_CMD_COUNT,
};

static_assert(RPC_CMD_HELLO == 14, "RPC_CMD_HELLO must be always 14");
static_assert(RPC_CMD_ACQUIRE_WEIGHTS == 24 && RPC_CMD_PUBLISH_WEIGHTS == 25,
              "Preserve the RPC 6.4 resident-weight commands");

// Try RPC_CMD_SET_TENSOR_HASH first when data size is larger than this threshold
const size_t HASH_THRESHOLD = 10 * 1024 * 1024;

struct rpc_msg_hello_req {
    uint8_t conn_caps[RPC_CONN_CAPS_SIZE];
};

struct rpc_msg_profile_req {
    uint64_t window;
    uint32_t capacity;
    uint32_t reserved;
};

struct rpc_msg_profile_header {
    uint64_t window;
    uint64_t total;
    uint32_t count;
    uint32_t overflow;
};

static_assert(sizeof(ggml_backend_timing_sample) == 12, "timing sample wire layout");

struct rpc_timing_finish_req {
    uint32_t device;
    uint32_t capacity;
};

static size_t timing_response_size(size_t capacity) {
    return std::max(size_t(4096), sizeof(uint32_t) + capacity * sizeof(ggml_backend_timing_sample));
}

static_assert(sizeof(ggml_rpc_profile_record) == 48, "profile record wire layout");

struct rpc_msg_hello_rsp {
    uint8_t major;
    uint8_t minor;
    uint8_t patch;
    uint8_t padding;
    uint8_t conn_caps[RPC_CONN_CAPS_SIZE];
};

enum rpc_policy : uint32_t {
    RPC_ALLOC_POLICY_EXACT_F32 = 1 << 0,
    RPC_POLICY_MASK_PREFIX     = 1 << 1,
};

struct rpc_mask_prefix {
    rpc_tensor tensor;
    uint32_t cols;
    uint32_t rows;
};

static constexpr size_t mask_max_bytes = 256 * 1024 * 1024;
static constexpr uint32_t mask_min_cols = 64;
static constexpr size_t mask_max_wire = sizeof(rpc_mask_prefix) + sizeof(uint32_t) * (mask_max_bytes / mask_min_cols / 2);

struct rpc_msg_device_count_rsp {
    uint32_t device_count;
};

struct rpc_msg_get_alloc_size_req {
    uint32_t   device;
    rpc_tensor tensor;
    rpc_tensor srcs[GGML_MAX_SRC];
};

struct rpc_msg_get_alloc_size_rsp {
    uint64_t alloc_size;
};

struct rpc_msg_init_tensor_req {
    rpc_tensor tensor;
};

// The stable model key identifies the contents. Descriptors independently identify
// the native allocation order and layout within the worker.
struct rpc_weight_tensor {
    uint32_t type;
    uint32_t ne[GGML_MAX_DIMS];
    char name[GGML_MAX_NAME];
};

struct rpc_weights_req {
    uint32_t device;
    uint32_t count;
    uint64_t reserve_bytes;
    uint8_t key[GGML_RPC_WEIGHT_KEY_SIZE];
};

struct rpc_weights_rsp {
    uint32_t status;
    uint64_t handle;
    uint64_t base;
    uint64_t bytes;
    uint64_t generation;
    // Followed by one uint64_t offset per requested tensor.
};

struct rpc_publish_weights_rsp {
    uint8_t published;
    uint64_t uploaded_bytes;
};

struct rpc_msg_alloc_buffer_req {
    uint32_t device;
    uint64_t size;
};

struct rpc_msg_alloc_buffer_rsp {
    uint64_t remote_ptr;
    uint64_t remote_size;
};

struct rpc_msg_get_alignment_req {
    uint32_t device;
};

struct rpc_msg_get_alignment_rsp {
    uint64_t alignment;
};

struct rpc_msg_get_max_size_req {
    uint32_t device;
};

struct rpc_msg_get_max_size_rsp {
    uint64_t max_size;
};

struct rpc_msg_buffer_get_base_req {
    uint64_t remote_ptr;
};

struct rpc_msg_buffer_get_base_rsp {
    uint64_t base_ptr;
};

struct rpc_msg_free_buffer_req {
    uint64_t remote_ptr;
};

struct rpc_msg_buffer_clear_req {
    uint64_t remote_ptr;
    uint8_t value;
};

struct rpc_msg_memset_tensor_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t size;
    uint8_t value;
};

struct rpc_msg_set_tensor_hash_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t hash;
};

struct rpc_msg_set_tensor_hash_rsp {
    uint8_t result;
};

struct rpc_msg_get_tensor_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t size;
};

struct rpc_msg_copy_tensor_req {
    rpc_tensor src;
    rpc_tensor dst;
};

struct rpc_msg_copy_tensor_rsp {
    uint8_t result;
};

struct rpc_msg_get_device_memory_req {
    uint32_t device;
};

struct rpc_msg_get_device_memory_rsp {
    uint64_t free_mem;
    uint64_t total_mem;
};

struct rpc_msg_graph_recompute_req {
    uint32_t device;
};

#pragma pack(pop)

// RPC data structures

static ggml_guid_t ggml_backend_rpc_guid() {
    static ggml_guid guid = {0x99, 0x68, 0x5b, 0x6c, 0xd2, 0x83, 0x3d, 0x24, 0x25, 0x36, 0x72, 0xe1, 0x5b, 0x0e, 0x14, 0x03};
    return &guid;
}

struct ggml_backend_rpc_device_context {
    std::string endpoint;
    uint32_t    device;
    std::string name;
    std::string description;
    uint64_t    last_graph_uid;
};

struct ggml_backend_rpc_buffer_type_context {
    std::string endpoint;
    uint32_t    device;
    std::string name;
    size_t      alignment;
    size_t      max_size;
};

class rpc_dispatcher;
struct ggml_backend_rpc_context {
    std::shared_ptr<rpc_dispatcher> dispatcher;
    uint32_t                        device;
    std::string                     name;
};

struct ggml_backend_rpc_buffer_context {
    std::shared_ptr<rpc_dispatcher>   dispatcher;
    void                            * base_ptr;
    uint64_t                          remote_ptr;
    ggml_rpc_weight_status            weight_status = GGML_RPC_WEIGHT_UNAVAILABLE;
    ggml_backend_rpc_device_context * weight_device = nullptr;
};

// RPC helper functions

// Computes FNV-1a hash of the data
static uint64_t fnv_hash(const uint8_t * data, size_t len, uint64_t hash = 0xcbf29ce484222325ULL) {
    const uint64_t fnv_prime = 0x100000001b3ULL;

    for (size_t i = 0; i < len; ++i) {
        hash ^= data[i];
        hash *= fnv_prime;
    }
    return hash;
}

static bool send_msg(socket_ptr sock, const void * msg, size_t msg_size) {
    if (!sock->send_data(&msg_size, sizeof(msg_size))) {
        return false;
    }
    if (!sock->send_data(msg, msg_size)) {
        return false;
    }
    return sock->flush();
}

static bool recv_msg(socket_ptr sock, void * msg, size_t msg_size) {
    uint64_t size;
    if (!sock->recv_data(&size, sizeof(size))) {
        return false;
    }
    if (size != msg_size) {
        return false;
    }
    return sock->recv_data(msg, msg_size);
}

static bool recv_msg(socket_ptr sock, std::vector<uint8_t> & input, uint64_t limit = UINT64_MAX) {
    uint64_t size;
    if (!sock->recv_data(&size, sizeof(size)) || size > limit) {
        return false;
    }
    try {
        input.resize(size);
    } catch (const std::bad_alloc & e) {
        GGML_LOG_ERROR("Failed to allocate input buffer of size %" PRIu64 "\n", size);
        return false;
    }
    return sock->recv_data(input.data(), size);
}

static bool parse_endpoint(const std::string & endpoint, std::string & host, int & port) {
    size_t pos = endpoint.find(':');
    if (pos == std::string::npos) {
        return false;
    }
    host = endpoint.substr(0, pos);
    try {
        port = std::stoi(endpoint.substr(pos + 1));
    } catch (...) {
        return false;
    }
    return true;
}

// RPC request : | rpc_cmd (1 byte) | request_size (8 bytes) | request_data (request_size bytes) |
// No response
static bool send_rpc_cmd(socket_ptr sock, enum rpc_cmd cmd, const void * input, size_t input_size) {
    uint8_t cmd_byte = cmd;
    if (!sock->send_data(&cmd_byte, sizeof(cmd_byte))) {
        return false;
    }
    if (!sock->send_data(&input_size, sizeof(input_size))) {
        return false;
    }
    if (!sock->send_data(input, input_size)) {
        return false;
    }
    return sock->flush();
}

// RPC request : | rpc_cmd (1 byte) | request_size (8 bytes) | request_data (request_size bytes) |
// RPC response: | response_size (8 bytes) | response_data (response_size bytes) |
static bool send_rpc_cmd(socket_ptr sock, enum rpc_cmd cmd, const void * input, size_t input_size, void * output, size_t output_size) {
    if (!send_rpc_cmd(sock, cmd, input, input_size)) {
        return false;
    }
    uint64_t out_size;
    if (!sock->recv_data(&out_size, sizeof(out_size))) {
        return false;
    }
    if (out_size != output_size) {
        return false;
    }
    if (!sock->recv_data(output, output_size)) {
        return false;
    }
    return true;
}

// RPC client-side implementation

static constexpr uint8_t rpc_transport_minor = 7;

// Performs HELLO handshake with transport auto-negotiation.
// Advertises local capabilities via conn_caps; if the server responds with
// matching capabilities, the socket is upgraded transparently.
static bool negotiate_hello(const std::shared_ptr<socket_t> & sock, uint8_t & server_minor) {
    rpc_msg_hello_req request = {};
    rpc_msg_hello_rsp response = {};

    sock->get_caps(request.conn_caps);

    bool status = send_rpc_cmd(sock, RPC_CMD_HELLO, &request, sizeof(request), &response, sizeof(response));
    RPC_STATUS_ASSERT(status);

    if (response.major != RPC_PROTO_MAJOR_VERSION || response.minor > RPC_PROTO_MINOR_VERSION) {
        GGML_LOG_ERROR("RPC server version mismatch: %d.%d.%d\n",
                       response.major, response.minor, response.patch);
        return false;
    }
    // The 6.5 and 6.6 experimental workers used different transport command IDs.
    if (response.minor >= 5 && response.minor < rpc_transport_minor) {
        GGML_LOG_ERROR("RPC server version %d.%d.%d is ambiguous; rebuild the worker with RPC 6.7 or later\n",
                       response.major, response.minor, response.patch);
        return false;
    }

    sock->update_caps(response.conn_caps);
    server_minor = response.minor;
    return true;
}

template <typename T>
class message_queue {
public:
    message_queue() {}

    bool push(const T &value) {
        std::unique_lock<std::mutex> lock(mutex);
        if (interrupted) {
            return false;
        }
        queue.push(value);
        cvar.notify_all();
        return true;
    }

    bool pop(T* out) {
        std::unique_lock<std::mutex> lock(mutex);
        cvar.wait(lock, [this] { return !queue.empty() || interrupted; });
        if (interrupted) {
            return false;
        }
        *out = queue.front();
        queue.pop();
        return true;
    }

    void interrupt() {
        std::unique_lock<std::mutex> lock(mutex);
        interrupted = true;
        lock.unlock();
        cvar.notify_all();
    }

private:
    bool interrupted = false;
    std::queue<T> queue;
    std::mutex mutex;
    std::condition_variable cvar;
};

static constexpr size_t graph_cache_slots = 96;
static constexpr size_t graph_cache_max_wire = 256 * 1024;
struct graph_cache_key {
    uint32_t device;
    uint32_t slot;
};


static bool rpc_feature_enabled(const char * name) {
    const char * value = std::getenv(name);
    return value == nullptr || std::strcmp(value, "0") != 0;
}

class rpc_dispatcher {
public:
    rpc_dispatcher() {
    }

    void send(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size);
    void send(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, void * output, size_t output_size);
    void send_async(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size);
    void send_async(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, void * output, size_t output_size);

    ggml_backend_event_t event_new(ggml_backend_dev_t dev);
    void event_free(ggml_backend_event_t event);
    void event_synchronize(ggml_backend_event_t event);
    void event_record(ggml_backend_event_t event);
    void synchronize();
    bool profile_begin(uint64_t window, uint32_t capacity);
    bool profile_end(uint64_t window, ggml_rpc_profile_record * records, uint32_t capacity, uint32_t * count);
    void profile_submission(uint32_t device, uint32_t n_nodes, bool reused);

    uint32_t policy(uint32_t device) {
        if (server_minor < 8) {
            return 0;
        }
        std::lock_guard<std::mutex> lock(policy_mutex);
        auto it = policies.find(device);
        if (it != policies.end()) {
            return it->second;
        }
        uint32_t flags;
        send(RPC_CMD_GET_ALLOC_POLICY, std::make_shared<uint32_t>(device), sizeof(device), &flags, sizeof(flags));
        policies.emplace(device, flags);
        return flags;
    }

    bool supports_resident_weights() const { return server_minor >= 4; }
    bool supports_timing() const { return server_minor >= 3; }
    bool supports_uncached_upload() const { return server_minor >= 2; }

    bool supports_batch_readback() const { return server_minor >= rpc_transport_minor && batch_readback; }
    bool supports_graph_cache() const { return server_minor >= rpc_transport_minor && cache_graphs; }
    void submit_cached_graph(uint32_t device, uint32_t nodes, const uint8_t * bytes, size_t size);

    void start(const std::string & endpoint);
    void work();

    ~rpc_dispatcher();

private:
    struct rpc_msg {
        rpc_cmd                       cmd;
        std::shared_ptr<const void>   input;
        size_t                        input_size;
        void                        * output;
        size_t                        output_size;
        std::promise<void>            completion;
    };
    using rpc_msg_ptr   = std::shared_ptr<rpc_msg>;
    using rpc_msg_queue = message_queue<rpc_msg_ptr>;
    struct rpc_event {
        rpc_msg_ptr              msg;
        std::shared_future<void> sf;
    };
    rpc_msg_queue    queue;
    socket_ptr       sock;
    std::atomic_bool running;
    std::thread      thread;
    const bool batch_readback = rpc_feature_enabled("GGML_RPC_BATCH_READBACK");
    const bool cache_graphs = rpc_feature_enabled("GGML_RPC_GRAPH_CACHE");
    uint8_t server_minor = 0;
    std::mutex policy_mutex;
    std::unordered_map<uint32_t, uint32_t> policies;
    struct cached_descriptor {
        size_t hash = 0;
        std::shared_ptr<std::vector<uint8_t>> message;
    };
    std::array<cached_descriptor, graph_cache_slots> graph_cache;
    size_t next_graph_slot = 0;
    std::mutex graph_cache_mutex;
    uint64_t profile_window = 0;
    uint32_t profile_capacity = 0;
    uint64_t profile_total = 0;
    std::vector<ggml_rpc_profile_record> profile_expected;
};

static size_t profile_response_size(uint32_t capacity) {
    return std::max(size_t(4096), sizeof(rpc_msg_profile_header) + size_t(capacity)*sizeof(ggml_rpc_profile_record));
}

bool rpc_dispatcher::profile_begin(uint64_t window, uint32_t capacity) {
    if (server_minor < 1 || profile_window || !window || !capacity || capacity > GGML_RPC_PROFILE_MAX_RECORDS) return false;
    profile_expected.clear();
    profile_expected.reserve(capacity);
    profile_window = window;
    profile_capacity = capacity;
    profile_total = 0;
    auto request = std::make_shared<rpc_msg_profile_req>(rpc_msg_profile_req{window, capacity, 0});
    send_async(RPC_CMD_PROFILE_BEGIN, request, sizeof(*request));
    return true;
}

void rpc_dispatcher::profile_submission(uint32_t device, uint32_t n_nodes, bool reused) {
    if (!profile_window) return;
    if (profile_expected.size() < profile_capacity) {
        profile_expected.push_back({profile_total, 0, 0, 0, device, n_nodes, uint32_t(reused), 0});
    }
    ++profile_total;
}

bool rpc_dispatcher::profile_end(uint64_t window, ggml_rpc_profile_record * records, uint32_t capacity, uint32_t * count) {
    if (!profile_window || profile_window != window || capacity != profile_capacity || !records || !count) return false;
    auto request = std::make_shared<rpc_msg_profile_req>(rpc_msg_profile_req{window, capacity, 0});
    std::vector<uint8_t> response(profile_response_size(capacity));
    send(RPC_CMD_PROFILE_END, request, sizeof(*request), response.data(), response.size());
    rpc_msg_profile_header header;
    memcpy(&header, response.data(), sizeof(header));
    bool valid = header.window == window && header.total == profile_total && header.count == profile_expected.size() && !header.overflow;
    *count = 0;
    if (valid) {
        for (size_t i = 0; i < profile_expected.size(); ++i) {
            ggml_rpc_profile_record record;
            memcpy(&record, response.data() + sizeof(header) + i*sizeof(record), sizeof(record));
            const auto & expected = profile_expected[i];
            if (record.sequence != expected.sequence || record.device != expected.device || record.n_nodes != expected.n_nodes ||
                record.reused != expected.reused || record.status != GGML_STATUS_SUCCESS) {
                valid = false;
                break;
            }
            records[i] = record;
        }
        if (valid) *count = header.count;
    }
    profile_window = 0;
    return valid;
}

static void rpc_dispatcher_trampoline(rpc_dispatcher * dispatcher)
{
    dispatcher->work();
}

void rpc_dispatcher::send(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size) {
    std::unique_lock<std::mutex> lock(graph_cache_mutex, std::defer_lock);
    if (cmd == RPC_CMD_FREE_BUFFER) {
        lock.lock();
        graph_cache = {};
        next_graph_slot = 0;
    }
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = cmd;
    msg->input = input;
    msg->input_size = input_size;
    msg->output = nullptr;
    msg->output_size = 0;
    GGML_ASSERT(queue.push(msg));
    auto future = msg->completion.get_future();
    future.wait();
}

void rpc_dispatcher::send_async(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size) {
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = cmd;
    msg->input = input;
    msg->input_size = input_size;
    msg->output = nullptr;
    msg->output_size = 0;
    GGML_ASSERT(queue.push(msg));
}

void rpc_dispatcher::send(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, void * output, size_t output_size) {
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = cmd;
    msg->input = input;
    msg->input_size = input_size;
    msg->output = output;
    msg->output_size = output_size;
    GGML_ASSERT(queue.push(msg));
    auto future = msg->completion.get_future();
    future.wait();
}

void rpc_dispatcher::send_async(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, void * output, size_t output_size) {
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = cmd;
    msg->input = input;
    msg->input_size = input_size;
    msg->output = output;
    msg->output_size = output_size;
    GGML_ASSERT(queue.push(msg));
}

ggml_backend_event_t rpc_dispatcher::event_new(ggml_backend_dev_t dev) {
    rpc_event * ev = new rpc_event;
    ev->msg = std::make_shared<rpc_msg>();
    ev->msg->cmd = RPC_CMD_NONE;
    ev->sf = ev->msg->completion.get_future().share();
    GGML_ASSERT(queue.push(ev->msg));
    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ ev,
    };
}

void rpc_dispatcher::event_free(ggml_backend_event_t event) {
    rpc_event * ev = (rpc_event *)event->context;
    delete ev;
}

void rpc_dispatcher::event_synchronize(ggml_backend_event_t event) {
    rpc_event * ev = (rpc_event *)event->context;
    ev->sf.wait();
}

void rpc_dispatcher::event_record(ggml_backend_event_t event) {
    rpc_event * ev = (rpc_event *)event->context;
    ev->msg = std::make_shared<rpc_msg>();
    ev->msg->cmd = RPC_CMD_NONE;
    ev->sf = ev->msg->completion.get_future().share();
    GGML_ASSERT(queue.push(ev->msg));
}

void rpc_dispatcher::synchronize() {
    // to ensure all messages are processed, submit dummy message and wait for it to complete
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = RPC_CMD_NONE;
    GGML_ASSERT(queue.push(msg));
    msg->completion.get_future().wait();
}

void rpc_dispatcher::start(const std::string & endpoint) {
    std::string host;
    int port;
    if (!parse_endpoint(endpoint, host, port)) {
        GGML_ABORT("Failed to parse endpoint: %s\n", endpoint.c_str());
    }
    if (!rpc_transport_init()) {
        GGML_ABORT("RPC transport initialization failed\n");
    }

    sock = socket_t::connect(host.c_str(), port);
    if (sock == nullptr) {
        GGML_ABORT("Failed to connect to %s\n", endpoint.c_str());
    }
    if (!negotiate_hello(sock, server_minor)) {
        GGML_ABORT("RPC handshake failed for %s\n", endpoint.c_str());
    }
    LOG_DBG("[%s] connected to %s\n", __func__, endpoint.c_str());
    running = true;
    thread = std::thread(rpc_dispatcher_trampoline, this);
}

void rpc_dispatcher::work() {
    while (running) {
        rpc_msg_ptr msg_ptr;
        if (!queue.pop(&msg_ptr)) {
            break;
        }
        if (msg_ptr->cmd != RPC_CMD_NONE) {
            if (msg_ptr->output) {
                bool status = send_rpc_cmd(sock, msg_ptr->cmd, msg_ptr->input.get(), msg_ptr->input_size, msg_ptr->output, msg_ptr->output_size);
                RPC_STATUS_ASSERT(status);
            } else {
                bool status = send_rpc_cmd(sock, msg_ptr->cmd, msg_ptr->input.get(), msg_ptr->input_size);
                RPC_STATUS_ASSERT(status);
            }
        }
        msg_ptr->completion.set_value();
    }
}

rpc_dispatcher::~rpc_dispatcher() {
    running = false;
    queue.interrupt();
    sock = nullptr;
    if (thread.joinable()) {
        thread.join();
    }
}

static std::shared_ptr<rpc_dispatcher> get_dispatcher(const std::string & endpoint) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    static std::unordered_map<std::string, std::weak_ptr<rpc_dispatcher>> dispatchers;

    auto it = dispatchers.find(endpoint);
    if (it != dispatchers.end()) {
        if (auto dispatcher = it->second.lock()) {
            return dispatcher;
        }
    }

    auto dispatcher = std::make_shared<rpc_dispatcher>();
    dispatcher->start(endpoint);
    dispatchers[endpoint] = dispatcher;
    return dispatcher;
}

static void ggml_backend_rpc_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    auto request = std::make_shared<rpc_msg_free_buffer_req>();
    request->remote_ptr = ctx->remote_ptr;
    ctx->dispatcher->send(RPC_CMD_FREE_BUFFER, request, sizeof(*request));
    if (ctx->weight_device) ctx->weight_device->last_graph_uid = 0;
    delete ctx;
}

static void * ggml_backend_rpc_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    if (ctx->base_ptr != nullptr) {
        return ctx->base_ptr;
    }
    auto request = std::make_shared<rpc_msg_buffer_get_base_req>();
    request->remote_ptr = ctx->remote_ptr;
    rpc_msg_buffer_get_base_rsp response;
    ctx->dispatcher->send(RPC_CMD_BUFFER_GET_BASE, request, sizeof(*request), &response, sizeof(response));
    ctx->base_ptr = reinterpret_cast<void *>(response.base_ptr);
    return ctx->base_ptr;
}

static bool ggml_backend_buffer_is_rpc(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_rpc_buffer_free_buffer;
}

static rpc_tensor serialize_tensor(const ggml_tensor * tensor, const std::shared_ptr<rpc_dispatcher> & dispatcher = nullptr) {
    rpc_tensor result;
    if (!tensor) {
        memset(&result, 0, sizeof(result));
        return result;
    }

    result.id = reinterpret_cast<uint64_t>(tensor);
    result.type = tensor->type;
    if (tensor->buffer && ggml_backend_buffer_is_rpc(tensor->buffer)) {
        ggml_backend_buffer_t buffer = tensor->buffer;
        ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
        // ref: https://github.com/ggml-org/llama.cpp/pull/26500
        if (ctx != nullptr && (dispatcher == nullptr || ctx->dispatcher == dispatcher)) {
            result.buffer = ctx->remote_ptr;
            result.data = reinterpret_cast<uint64_t>(tensor->data);
        } else {
            result.buffer = 0;
            result.data = 0;
        }
    } else {
        result.buffer = 0;
        result.data   = 0;
    }
    for (uint32_t i = 0; i < GGML_MAX_DIMS; i++) {
        result.ne[i] = tensor->ne[i];
        result.nb[i] = tensor->nb[i];
    }
    result.op = tensor->op;
    for (uint32_t i = 0; i < GGML_MAX_OP_PARAMS / sizeof(int32_t); i++) {
        result.op_params[i] = tensor->op_params[i];
    }
    result.flags = tensor->flags;
    for (uint32_t i = 0; i < GGML_MAX_SRC; i++) {
        result.src[i] = reinterpret_cast<uint64_t>(tensor->src[i]);
    }
    result.view_src = reinterpret_cast<uint64_t>(tensor->view_src);
    result.view_offs = tensor->view_offs;

    // Avoid sending uninitialized data over the wire
    memset(result.name, 0, sizeof(result.name));
    result.use_count = 0;

    snprintf(result.name, GGML_MAX_NAME, "%s", tensor->name);
    return result;
}

static enum ggml_status ggml_backend_rpc_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;

    // CUDA backend on the server pads everything to 512 due to CUDA limitations.
    // Due to bandwidth constraints, we only call the server init tensor functions if necessary.
    // In particular, only quantized tensors need padding
    if (ggml_is_quantized(tensor->type) && (tensor->ne[0] % 512 != 0) && (tensor->view_src == nullptr)) {
        auto request = std::make_shared<rpc_msg_init_tensor_req>();
        request->tensor = serialize_tensor(tensor);
        ctx->dispatcher->send(RPC_CMD_INIT_TENSOR, request, sizeof(*request));
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_rpc_buffer_memset_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    auto request = std::make_shared<rpc_msg_memset_tensor_req>();
    request->tensor = serialize_tensor(tensor);
    request->offset = offset;
    request->size   = size;
    request->value  = value;
    ctx->dispatcher->send(RPC_CMD_MEMSET_TENSOR, request, sizeof(*request));
}

static rpc_cmd tensor_upload_command(const std::shared_ptr<rpc_dispatcher> & dispatcher, const ggml_tensor * tensor, size_t size) {
    ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (buffer && ggml_backend_buffer_is_rpc(buffer) &&
            static_cast<ggml_backend_rpc_buffer_context *>(buffer->context)->weight_status == GGML_RPC_WEIGHT_UPLOAD) {
        return RPC_CMD_SET_TENSOR_NO_CACHE;
    }
    if (size > HASH_THRESHOLD && buffer &&
        ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        dispatcher->supports_uncached_upload()) {
        return RPC_CMD_SET_TENSOR_NO_CACHE;
    }
    return RPC_CMD_SET_TENSOR;
}

template<typename T>
static bool scan_mask(const uint8_t * data, uint32_t cols, uint32_t rows, T neg_inf, uint32_t * counts) {
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t keep = 0;
        for (uint32_t c = 0; c < cols; ++c, data += sizeof(T)) {
            T bits;
            memcpy(&bits, data, sizeof(bits));
            if (bits == 0 && keep == c) {
                ++keep;
            } else if (bits != neg_inf) {
                return false;
            }
        }
        counts[r] = keep;
    }
    return true;
}

static bool try_mask_prefix(const std::shared_ptr<rpc_dispatcher> & dispatcher, const ggml_tensor * tensor,
                            const void * data, size_t offset, size_t size, bool async) {
    if (offset || size < 64 * 1024 || size > mask_max_bytes || tensor->ne[0] < mask_min_cols ||
            (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16) ||
            !ggml_is_contiguous(tensor) || size != ggml_nbytes(tensor) || !rpc_feature_enabled("GGML_RPC_COMPACT_MASK")) {
        return false;
    }
    auto buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (!buffer || !ggml_backend_buffer_is_rpc(buffer) || ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            static_cast<ggml_backend_rpc_buffer_context *>(buffer->context)->weight_status != GGML_RPC_WEIGHT_UNAVAILABLE) {
        return false;
    }
    auto * buft = static_cast<ggml_backend_rpc_buffer_type_context *>(buffer->buft->context);
    if (!(dispatcher->policy(buft->device) & RPC_POLICY_MASK_PREFIX)) {
        return false;
    }

    const uint32_t cols = tensor->ne[0];
    const uint32_t rows = ggml_nrows(tensor);
    const size_t words = sizeof(rpc_mask_prefix) / sizeof(uint32_t);
    std::shared_ptr<uint32_t> request(new uint32_t[words + rows], std::default_delete<uint32_t[]>());
    auto * counts = request.get() + words;
    const auto * bytes = static_cast<const uint8_t *>(data);
    const bool valid = tensor->type == GGML_TYPE_F32
        ? scan_mask<uint32_t>(bytes, cols, rows, 0xff800000, counts)
        : scan_mask<uint16_t>(bytes, cols, rows, 0xfc00, counts);
    if (!valid) {
        return false;
    }
    const rpc_mask_prefix header{serialize_tensor(tensor), cols, rows};
    memcpy(request.get(), &header, sizeof(header));
    const size_t wire_size = sizeof(header) + rows * sizeof(uint32_t);
    if (async) {
        dispatcher->send_async(RPC_CMD_SET_MASK_PREFIX, request, wire_size);
    } else {
        dispatcher->send(RPC_CMD_SET_MASK_PREFIX, request, wire_size);
    }
    return true;
}

static void rpc_upload(const std::shared_ptr<rpc_dispatcher> & dispatcher, ggml_tensor * tensor,
                       const void * data, size_t offset, size_t size, bool async) {
    if (try_mask_prefix(dispatcher, tensor, data, offset, size, async)) {
        return;
    }
    rpc_tensor rpc_tensor = serialize_tensor(tensor);
    const rpc_cmd command = tensor_upload_command(dispatcher, tensor, size);
    if (command == RPC_CMD_SET_TENSOR && size > HASH_THRESHOLD) {
        auto request = std::make_shared<rpc_msg_set_tensor_hash_req>();
        request->tensor = rpc_tensor;
        request->offset = offset;
        request->hash = fnv_hash((const uint8_t*)data, size);
        rpc_msg_set_tensor_hash_rsp response;
        dispatcher->send(RPC_CMD_SET_TENSOR_HASH, request, sizeof(*request), &response, sizeof(response));
        if (response.result) {
            // the server has the same data, no need to send it
            return;
        }
    }
    // input serialization format: | rpc_tensor | offset (8 bytes) | data (size bytes)
    size_t input_size = sizeof(rpc_tensor) + sizeof(uint64_t) + size;
    uint8_t * input = new uint8_t[input_size]();
    memcpy(input, &rpc_tensor, sizeof(rpc_tensor));
    memcpy(input + sizeof(rpc_tensor), &offset, sizeof(offset));
    memcpy(input + sizeof(rpc_tensor) + sizeof(offset), data, size);
    std::shared_ptr<uint8_t> input_ptr(input, std::default_delete<uint8_t[]>());
    if (async) {
        dispatcher->send_async(command, input_ptr, input_size);
    } else {
        dispatcher->send(command, input_ptr, input_size);
    }
}

static void ggml_backend_rpc_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    rpc_upload(ctx->dispatcher, tensor, data, offset, size, false);
}

static void ggml_backend_rpc_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    auto request = std::make_shared<rpc_msg_get_tensor_req>();
    request->tensor = serialize_tensor(tensor);
    request->offset = offset;
    request->size = size;
    ctx->dispatcher->send(RPC_CMD_GET_TENSOR, request, sizeof(*request), data, size);
}

static bool ggml_backend_rpc_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_rpc(src->buffer)) {
        // check if src and dst are on the same server
        ggml_backend_buffer_t src_buffer = src->buffer;
        ggml_backend_rpc_buffer_context * src_ctx = (ggml_backend_rpc_buffer_context *)src_buffer->context;
        ggml_backend_buffer_t dst_buffer = dst->buffer;
        ggml_backend_rpc_buffer_context * dst_ctx = (ggml_backend_rpc_buffer_context *)dst_buffer->context;
        if (src_ctx->dispatcher != dst_ctx->dispatcher) {
            return false;
        }
        ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
        auto request = std::make_shared<rpc_msg_copy_tensor_req>();
        request->src = serialize_tensor(src);
        request->dst = serialize_tensor(dst);
        rpc_msg_copy_tensor_rsp response;
        ctx->dispatcher->send(RPC_CMD_COPY_TENSOR, request, sizeof(*request), &response, sizeof(response));
        return response.result;
    }
    return false;
}

static void ggml_backend_rpc_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    auto request = std::make_shared<rpc_msg_buffer_clear_req>();
    request->remote_ptr = ctx->remote_ptr;
    request->value = value;
    ctx->dispatcher->send(RPC_CMD_BUFFER_CLEAR, request, sizeof(*request));
}

static ggml_backend_buffer_i ggml_backend_rpc_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_rpc_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_rpc_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_rpc_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_rpc_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_rpc_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_rpc_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_rpc_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_rpc_buffer_clear,
    /* .reset           = */ NULL,
};

static const char * ggml_backend_rpc_buffer_type_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_rpc_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    auto request = std::make_shared<rpc_msg_alloc_buffer_req>();
    request->device = buft_ctx->device;
    request->size = size;
    rpc_msg_alloc_buffer_rsp response;

    auto dispatcher = get_dispatcher(buft_ctx->endpoint);
    dispatcher->send(RPC_CMD_ALLOC_BUFFER, request, sizeof(*request), &response, sizeof(response));
    if (response.remote_ptr != 0) {
        ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buft,
            ggml_backend_rpc_buffer_interface,
            new ggml_backend_rpc_buffer_context{dispatcher, nullptr, response.remote_ptr},
            response.remote_size);
        return buffer;
    } else {
        return nullptr;
    }
}

static size_t get_alignment(const std::shared_ptr<rpc_dispatcher> & dispatcher, uint32_t device) {
    auto request = std::make_shared<rpc_msg_get_alignment_req>();
    request->device = device;
    rpc_msg_get_alignment_rsp response;
    dispatcher->send(RPC_CMD_GET_ALIGNMENT, request, sizeof(*request), &response, sizeof(response));
    return response.alignment;
}

static size_t ggml_backend_rpc_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->alignment;
}

static size_t get_max_size(const std::shared_ptr<rpc_dispatcher> & dispatcher, uint32_t device) {
    auto request = std::make_shared<rpc_msg_get_max_size_req>();
    request->device = device;
    rpc_msg_get_max_size_rsp response;
    dispatcher->send(RPC_CMD_GET_MAX_SIZE, request, sizeof(*request), &response, sizeof(response));
    return response.max_size;
}

static size_t ggml_backend_rpc_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->max_size;
}

static size_t ggml_backend_rpc_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    // should we query the remote server for the actual size
    bool rpc_get = false;

    // See comments in init_tensor.
    rpc_get |= ggml_is_quantized(tensor->type) && (tensor->ne[0] % 512 != 0) && (tensor->view_src == nullptr);

    // [TAG_ALLOC_SIZE_EXPAND]
    // ops that may require additional memory for fleeting data on certain backends
    // ref: https://github.com/ggml-org/llama.cpp/pull/15966
    rpc_get |= ggml_op_alloc_size_may_expand(tensor->op);

    if (rpc_get) {
        ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;

        if (tensor->type == GGML_TYPE_F32 && tensor->op != GGML_OP_NONE &&
                rpc_feature_enabled("GGML_RPC_LOCAL_ALLOC_SIZE") &&
                (get_dispatcher(buft_ctx->endpoint)->policy(buft_ctx->device) & RPC_ALLOC_POLICY_EXACT_F32)) {
            return ggml_nbytes(tensor);
        }

        // Cache key for calls to read the alloc_size.
        // We deliberately exclude src tensor dimensions from the key because:
        // 1. For CPU backends, alloc_size = ggml_nbytes(output) regardless of src shapes
        // 2. For GPU backends, the reservation graph uses max dimensions, so the
        //    cached value from reservation is always >= any subsequent request
        // 3. Including src dims causes cache misses per-ubatch (e.g. growing KV cache)
        //    which blocks the main thread behind in-flight GRAPH_COMPUTE commands
        struct alloc_size_cache_key {
            uint32_t device;
            uint32_t type;
            uint32_t op;
            int32_t  op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
            uint32_t ne[GGML_MAX_DIMS];
        };

        alloc_size_cache_key key = {};
        key.device = buft_ctx->device;
        key.type = tensor->type;
        key.op = tensor->op;
        memcpy(key.op_params, tensor->op_params, sizeof(key.op_params));
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            key.ne[i] = (uint32_t)tensor->ne[i];
        }

        uint64_t cache_hash = fnv_hash((const uint8_t *)&key, sizeof(key));
        cache_hash = fnv_hash((const uint8_t *)buft_ctx->endpoint.data(), buft_ctx->endpoint.size(), cache_hash);

        // alloc sizes are immutable for a given tensor configuration
        static std::mutex cache_mutex;
        static std::unordered_map<uint64_t, size_t> cache;

        {
            std::lock_guard<std::mutex> lock(cache_mutex);
            auto it = cache.find(cache_hash);
            if (it != cache.end()) {
                return it->second;
            }
        }

        auto request = std::make_shared<rpc_msg_get_alloc_size_req>();
        request->device = buft_ctx->device;
        request->tensor = serialize_tensor(tensor);

        // .get_alloc_size could be a function of the tensor's srcs, so we must serialize them as well
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            request->srcs[i] = serialize_tensor(tensor->src[i]);
        }

        rpc_msg_get_alloc_size_rsp response;
        auto dispatcher = get_dispatcher(buft_ctx->endpoint);
        dispatcher->send(RPC_CMD_GET_ALLOC_SIZE, request, sizeof(*request), &response, sizeof(response));

        {
            std::lock_guard<std::mutex> lock(cache_mutex);
            cache[cache_hash] = response.alloc_size;
        }

        return response.alloc_size;
    }

    return ggml_nbytes(tensor);
}

static ggml_backend_buffer_type_i ggml_backend_rpc_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_rpc_buffer_type_name,
    /* .alloc_buffer     = */ ggml_backend_rpc_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_rpc_buffer_type_get_alignment,
    /* .get_max_size     = */ ggml_backend_rpc_get_max_size,
    /* .get_alloc_size   = */ ggml_backend_rpc_buffer_type_get_alloc_size,
    /* .is_host          = */ NULL,
};

static const char * ggml_backend_rpc_name(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;

    return rpc_ctx->name.c_str();
}

static void ggml_backend_rpc_free(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    delete rpc_ctx;
    delete backend;
}

static void ggml_backend_rpc_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_rpc_context * ctx = (ggml_backend_rpc_context *)backend->context;
    rpc_upload(ctx->dispatcher, tensor, data, offset, size, true);
}

static constexpr size_t readback_max_items = 8;
static constexpr size_t readback_max_bytes = 512 * 1024;

static bool rpc_copy_batch(ggml_backend_t source, ggml_backend_t target,
                           const ggml_tensor * const * inputs, ggml_tensor * const * outputs, size_t count) {
    if (count < 2 || count > readback_max_items) {
        return false;
    }
    auto * rpc = static_cast<ggml_backend_rpc_context *>(source->context);
    if (!rpc->dispatcher->supports_batch_readback()) {
        return false;
    }
    auto requests = std::make_shared<std::array<rpc_msg_get_tensor_req, readback_max_items>>();
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto * src = inputs[i];
        auto * dst = outputs[i];
        auto * buf = src->view_src ? src->view_src->buffer : src->buffer;
        auto * dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
        if (!buf || !dst_buf || !src->data || !dst->data || !ggml_backend_buffer_is_rpc(buf) ||
            ggml_backend_buffer_is_rpc(dst_buf) ||
            ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            ggml_backend_buffer_get_usage(dst_buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            (src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_F16 && src->type != GGML_TYPE_BF16) ||
            !ggml_are_same_layout(src, dst)) {
            return false;
        }
        auto * context = static_cast<ggml_backend_rpc_buffer_context *>(buf->context);
        const size_t size = ggml_nbytes(src);
        if (rpc->dispatcher != context->dispatcher || !size || size > readback_max_bytes - total) {
            return false;
        }
        for (size_t j = 0; j < i; ++j) {
            const auto a = reinterpret_cast<uintptr_t>(dst->data);
            const auto b = reinterpret_cast<uintptr_t>(outputs[j]->data);
            if (a < b ? b - a < size : a - b < (*requests)[j].size) {
                return false;
            }
        }
        (*requests)[i] = {serialize_tensor(src), 0, size};
        total += size;
    }

    std::vector<uint8_t> response(total);
    rpc->dispatcher->send(RPC_CMD_GET_TENSOR_BATCH,
                         std::shared_ptr<const void>(requests, requests->data()),
                         count * sizeof(rpc_msg_get_tensor_req), response.data(), response.size());
    ggml_backend_synchronize(target);
    size_t offset = 0;
    for (size_t i = 0; i < count; ++i) {
        const size_t size = (*requests)[i].size;
        ggml_backend_tensor_set(outputs[i], response.data() + offset, 0, size);
        offset += size;
    }
    return true;
}

static void ggml_backend_rpc_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_rpc_context * ctx = (ggml_backend_rpc_context *)backend->context;
    auto request = std::make_shared<rpc_msg_get_tensor_req>();
    request->tensor = serialize_tensor(tensor);
    request->offset = offset;
    request->size = size;
    ctx->dispatcher->send_async(RPC_CMD_GET_TENSOR, request, sizeof(*request), data, size);
}

static void ggml_backend_rpc_synchronize(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    rpc_ctx->dispatcher->synchronize();
}

static void add_tensor(ggml_tensor * tensor, const ggml_cgraph * cgraph, const std::shared_ptr<rpc_dispatcher> & dispatcher, std::vector<rpc_tensor> & tensors, std::unordered_set<ggml_tensor*> & visited) {
    if (tensor == nullptr) {
        return;
    }
    if (visited.find(tensor) != visited.end()) {
        return;
    }
    visited.insert(tensor);
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        add_tensor(tensor->src[i], cgraph, dispatcher, tensors, visited);
    }
    add_tensor(tensor->view_src, cgraph, dispatcher, tensors, visited);
    rpc_tensor result = serialize_tensor(tensor, dispatcher);
    const size_t hash_pos = ggml_hash_find(&cgraph->visited_hash_set, tensor);
    if (hash_pos != GGML_HASHSET_FULL && ggml_bitset_get(cgraph->visited_hash_set.used, hash_pos)) {
        result.use_count = cgraph->use_counts[hash_pos];
    }
    tensors.push_back(result);
}

static uint8_t * serialize_graph(uint32_t device, const ggml_cgraph * cgraph, const std::shared_ptr<rpc_dispatcher> & dispatcher, size_t * output_size) {
    uint32_t n_nodes = cgraph->n_nodes;
    std::vector<rpc_tensor> tensors;
    std::unordered_set<ggml_tensor*> visited;
    for (uint32_t i = 0; i < n_nodes; i++) {
        add_tensor(cgraph->nodes[i], cgraph, dispatcher, tensors, visited);
    }
    // serialization format:
    // | device (4 bytes) | n_nodes (4 bytes) | nodes (n_nodes * sizeof(uint64_t) | n_tensors (4 bytes) | tensors (n_tensors * sizeof(rpc_tensor)) |
    uint32_t n_tensors = tensors.size();
    *output_size = 2*sizeof(uint32_t) + n_nodes * sizeof(uint64_t) + sizeof(uint32_t) + n_tensors * sizeof(rpc_tensor);
    uint8_t * output = new uint8_t[*output_size]();
    uint8_t * dest = output;
    memcpy(dest, &device, sizeof(device));
    dest += sizeof(device);
    memcpy(dest, &n_nodes, sizeof(n_nodes));
    dest += sizeof(n_nodes);
    for (uint32_t i = 0; i < n_nodes; i++) {
        memcpy(dest + i * sizeof(uint64_t), &cgraph->nodes[i], sizeof(uint64_t));
    }
    dest += n_nodes * sizeof(uint64_t);
    memcpy(dest, &n_tensors, sizeof(n_tensors));
    dest += sizeof(n_tensors);
    rpc_tensor * out_tensors = (rpc_tensor *)dest;
    memcpy(out_tensors, tensors.data(), n_tensors * sizeof(rpc_tensor));
    return output;
}

void rpc_dispatcher::submit_cached_graph(uint32_t device, uint32_t nodes, const uint8_t * bytes, size_t size) {
    const auto hash = std::hash<std::string_view>{}({reinterpret_cast<const char *>(bytes), size});
    std::lock_guard<std::mutex> guard(graph_cache_mutex);
    for (size_t slot = 0; slot < graph_cache.size(); ++slot) {
        const auto & entry = graph_cache[slot];
        if (entry.message && entry.hash == hash && entry.message->size() == sizeof(graph_cache_key) + size &&
            memcmp(entry.message->data() + sizeof(graph_cache_key), bytes, size) == 0) {
            auto key = std::make_shared<graph_cache_key>(graph_cache_key{device, uint32_t(slot)});
            profile_submission(device, nodes, true);
            send_async(RPC_CMD_GRAPH_CACHE_RUN, key, sizeof(*key));
            return;
        }
    }

    const auto slot = next_graph_slot++ % graph_cache.size();
    const graph_cache_key key{device, uint32_t(slot)};
    auto message = std::make_shared<std::vector<uint8_t>>(sizeof(key) + size);
    memcpy(message->data(), &key, sizeof(key));
    memcpy(message->data() + sizeof(key), bytes, size);
    graph_cache[slot] = {hash, message};
    profile_submission(device, nodes, false);
    send_async(RPC_CMD_GRAPH_CACHE_STORE, std::shared_ptr<const void>(message, message->data()), message->size());
}

static enum ggml_status ggml_backend_rpc_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    ggml_backend_dev_t rpc_dev = ggml_backend_get_device(backend);
    ggml_backend_rpc_device_context * rpc_dev_ctx = (ggml_backend_rpc_device_context *)rpc_dev->context;

    GGML_ASSERT(cgraph->n_nodes > 0);
    if (cgraph->uid != 0 && rpc_dev_ctx->last_graph_uid == cgraph->uid) {
        rpc_ctx->dispatcher->profile_submission(rpc_ctx->device, cgraph->n_nodes, true);
        auto request = std::make_shared<rpc_msg_graph_recompute_req>();
        request->device = rpc_ctx->device;
        rpc_ctx->dispatcher->send_async(RPC_CMD_GRAPH_RECOMPUTE, request, sizeof(*request));
        return GGML_STATUS_SUCCESS;
    }

    size_t size = 0;
    std::shared_ptr<uint8_t> wire(serialize_graph(rpc_ctx->device, cgraph, rpc_ctx->dispatcher, &size),
                                  std::default_delete<uint8_t[]>());
    if (rpc_ctx->dispatcher->supports_graph_cache() && size <= graph_cache_max_wire) {
        // Cache commands restore the server's legacy graph slot after execution.
        rpc_ctx->dispatcher->submit_cached_graph(rpc_ctx->device, cgraph->n_nodes, wire.get(), size);
        return GGML_STATUS_SUCCESS;
    }

    rpc_dev_ctx->last_graph_uid = cgraph->uid;
    rpc_ctx->dispatcher->profile_submission(rpc_ctx->device, cgraph->n_nodes, false);
    rpc_ctx->dispatcher->send_async(RPC_CMD_GRAPH_COMPUTE, wire, size);
    return GGML_STATUS_SUCCESS;
}

bool ggml_backend_rpc_profile_begin(ggml_backend_t backend, uint64_t window, uint32_t capacity) {
    if (!ggml_backend_is_rpc(backend)) return false;
    auto * ctx = static_cast<ggml_backend_rpc_context *>(backend->context);
    return ctx->dispatcher->profile_begin(window, capacity);
}

bool ggml_backend_rpc_profile_end(ggml_backend_t backend, uint64_t window,
        ggml_rpc_profile_record * records, uint32_t capacity, uint32_t * count) {
    if (!ggml_backend_is_rpc(backend)) return false;
    auto * ctx = static_cast<ggml_backend_rpc_context *>(backend->context);
    return ctx->dispatcher->profile_end(window, records, capacity, count);
}

static constexpr uint32_t max_resident_tensors = 8192;

ggml_rpc_weight_status ggml_backend_rpc_acquire_weights(
        ggml_backend_t backend, ggml_context * ctx, const uint8_t key[GGML_RPC_WEIGHT_KEY_SIZE],
        size_t reserve_bytes, ggml_backend_buffer_t * buffer) {
    *buffer = nullptr;
    if (!ggml_backend_is_rpc(backend)) return GGML_RPC_WEIGHT_UNAVAILABLE;
    auto * rpc = static_cast<ggml_backend_rpc_context *>(backend->context);
    if (!rpc->dispatcher->supports_resident_weights()) return GGML_RPC_WEIGHT_UNAVAILABLE;

    std::vector<ggml_tensor *> tensors;
    std::vector<rpc_weight_tensor> descriptors;
    for (auto * tensor = ggml_get_first_tensor(ctx); tensor; tensor = ggml_get_next_tensor(ctx, tensor)) {
        if (tensor->buffer || tensor->data || tensor->view_src || tensor->op != GGML_OP_NONE ||
                !ggml_is_contiguous(tensor) || ggml_is_empty(tensor) || tensors.size() == max_resident_tensors) {
            return GGML_RPC_WEIGHT_UNAVAILABLE;
        }
        rpc_weight_tensor desc{};
        desc.type = tensor->type;
        for (int dim = 0; dim < GGML_MAX_DIMS; ++dim) {
            if (tensor->ne[dim] > std::numeric_limits<int32_t>::max()) return GGML_RPC_WEIGHT_UNAVAILABLE;
            desc.ne[dim] = tensor->ne[dim];
        }
        snprintf(desc.name, sizeof(desc.name), "%s", tensor->name);
        tensors.push_back(tensor);
        descriptors.push_back(desc);
    }
    if (tensors.empty()) return GGML_RPC_WEIGHT_UNAVAILABLE;

    rpc_weights_req header{rpc->device, static_cast<uint32_t>(tensors.size()), reserve_bytes, {}};
    memcpy(header.key, key, sizeof(header.key));
    auto request = std::make_shared<std::vector<uint8_t>>(
        sizeof(header) + descriptors.size() * sizeof(rpc_weight_tensor));
    memcpy(request->data(), &header, sizeof(header));
    memcpy(request->data() + sizeof(header), descriptors.data(), request->size() - sizeof(header));
    std::vector<uint8_t> data(sizeof(rpc_weights_rsp) + tensors.size() * sizeof(uint64_t));
    rpc->dispatcher->send(RPC_CMD_ACQUIRE_WEIGHTS,
        std::shared_ptr<const void>(request, request->data()), request->size(), data.data(), data.size());

    rpc_weights_rsp response;
    memcpy(&response, data.data(), sizeof(response));
    auto status = static_cast<ggml_rpc_weight_status>(response.status);
    if (status == GGML_RPC_WEIGHT_UNAVAILABLE) return status;
    GGML_ASSERT(status == GGML_RPC_WEIGHT_UPLOAD || status == GGML_RPC_WEIGHT_HIT);
    auto * context = new ggml_backend_rpc_buffer_context{
        rpc->dispatcher, reinterpret_cast<void *>(response.base), response.handle, status,
        static_cast<ggml_backend_rpc_device_context *>(ggml_backend_get_device(backend)->context)};
    *buffer = ggml_backend_buffer_init(ggml_backend_get_default_buffer_type(backend),
        ggml_backend_rpc_buffer_interface, context, response.bytes);
    ggml_backend_buffer_set_usage(*buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (size_t i = 0; i < tensors.size(); ++i) {
        uint64_t offset;
        memcpy(&offset, data.data() + sizeof(response) + i * sizeof(offset), sizeof(offset));
        GGML_ASSERT(offset <= response.bytes && ggml_nbytes(tensors[i]) <= response.bytes - offset);
        // The worker calculated native layout and initialized storage. A hit only
        // attaches descriptors and must not run buffer initialization again.
        tensors[i]->buffer = *buffer;
        tensors[i]->data = reinterpret_cast<void *>(response.base + offset);
    }
    return status;
}

bool ggml_backend_rpc_publish_weights(ggml_backend_buffer_t buffer, uint64_t * upload_bytes) {
    if (!ggml_backend_buffer_is_rpc(buffer)) return false;
    auto * ctx = static_cast<ggml_backend_rpc_buffer_context *>(buffer->context);
    if (ctx->weight_status != GGML_RPC_WEIGHT_UPLOAD) return false;
    auto request = std::make_shared<rpc_msg_free_buffer_req>();
    request->remote_ptr = ctx->remote_ptr;
    rpc_publish_weights_rsp response{};
    ctx->dispatcher->send(RPC_CMD_PUBLISH_WEIGHTS, request, sizeof(*request), &response, sizeof(response));
    if (upload_bytes) *upload_bytes = response.uploaded_bytes;
    if (!response.published) return false;
    ctx->weight_status = GGML_RPC_WEIGHT_HIT;
    return true;
}

static bool rpc_timing_begin(ggml_backend_t backend, const int * ends, size_t count) {
    auto * ctx = static_cast<ggml_backend_rpc_context *>(backend->context);
    if (!ctx->dispatcher->supports_timing() || !ends || !count || count > GGML_RPC_PROFILE_MAX_RECORDS) {
        return false;
    }
    std::vector<uint32_t> words(1 + count);
    words[0] = ctx->device;
    for (size_t i = 0; i < count; ++i) {
        if (ends[i] <= (i ? ends[i - 1] : 0)) {
            return false;
        }
        words[i + 1] = uint32_t(ends[i]);
    }
    auto request = std::make_shared<std::vector<uint32_t>>(std::move(words));
    ctx->dispatcher->send_async(RPC_CMD_TIMING_BEGIN, std::shared_ptr<const void>(request, request->data()),
                                request->size() * sizeof(uint32_t));
    return true;
}

static size_t rpc_timing_finish(ggml_backend_t backend, ggml_backend_timing_sample * output, size_t capacity) {
    auto * ctx = static_cast<ggml_backend_rpc_context *>(backend->context);
    if (!ctx->dispatcher->supports_timing() || capacity > GGML_RPC_PROFILE_MAX_RECORDS) {
        return 0;
    }
    auto request = std::make_shared<rpc_timing_finish_req>(rpc_timing_finish_req{ctx->device, uint32_t(capacity)});
    std::vector<uint8_t> response(timing_response_size(capacity));
    ctx->dispatcher->send(RPC_CMD_TIMING_FINISH, request, sizeof(*request), response.data(), response.size());
    uint32_t count;
    memcpy(&count, response.data(), sizeof(count));
    if (!output || count > capacity) {
        return 0;
    }
    memcpy(output, response.data() + sizeof(count), count * sizeof(*output));
    return count;
}

static void ggml_backend_rpc_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    rpc_ctx->dispatcher->event_record(event);
}

static void ggml_backend_rpc_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    // this is noop for RPC as we have a single stream
    GGML_UNUSED(backend);
    GGML_UNUSED(event);
}

static ggml_backend_i ggml_backend_rpc_interface = {
    /* .get_name                = */ ggml_backend_rpc_name,
    /* .free                    = */ ggml_backend_rpc_free,
    /* .set_tensor_async        = */ ggml_backend_rpc_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_rpc_get_tensor_async,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ ggml_backend_rpc_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_rpc_graph_compute,
    /* .event_record            = */ ggml_backend_rpc_event_record,
    /* .event_wait              = */ ggml_backend_rpc_event_wait,
    /* .graph_optimize          = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_rpc_buffer_type(const char * endpoint, uint32_t device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    std::string buft_name = "RPC" + std::to_string(device) + "[" + std::string(endpoint) + "]";
    // NOTE: buffer types are allocated and never freed; this is by design
    static std::unordered_map<std::string, ggml_backend_buffer_type_t> buft_map;
    auto it = buft_map.find(buft_name);
    if (it != buft_map.end()) {
        return it->second;
    }
    auto dispatcher = get_dispatcher(endpoint);
    size_t alignment = get_alignment(dispatcher, device);
    size_t max_size = get_max_size(dispatcher, device);
    ggml_backend_rpc_buffer_type_context * buft_ctx = new ggml_backend_rpc_buffer_type_context {
        /* .endpoint  = */ endpoint,
        /* .device    = */ device,
        /* .name      = */ buft_name,
        /* .alignment = */ alignment,
        /* .max_size  = */ max_size
    };
    auto reg = ggml_backend_rpc_add_server(endpoint);
    ggml_backend_buffer_type_t buft = new ggml_backend_buffer_type {
        /* .iface   = */ ggml_backend_rpc_buffer_type_interface,
        /* .device  = */ ggml_backend_reg_dev_get(reg, device),
        /* .context = */ buft_ctx
    };
    buft_map[buft_name] = buft;
    return buft;
}

ggml_backend_t ggml_backend_rpc_init(const char * endpoint, uint32_t device) {
    std::string dev_name = "RPC" + std::to_string(device) + "[" + std::string(endpoint) + "]";
    auto dispatcher = get_dispatcher(endpoint);
    dispatcher->policy(device);
    ggml_backend_rpc_context * ctx = new ggml_backend_rpc_context {
        /* .dispatcher = */ dispatcher,
        /* .device     = */ device,
        /* .name       = */ dev_name,
    };
    auto reg = ggml_backend_rpc_add_server(endpoint);
    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ ggml_backend_rpc_guid(),
        /* .iface   = */ ggml_backend_rpc_interface,
        /* .device  = */ ggml_backend_reg_dev_get(reg, device),
        /* .context = */ ctx
    };
    return backend;
}

bool ggml_backend_is_rpc(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_rpc_guid());
}

void ggml_backend_rpc_get_device_memory(const char * endpoint, uint32_t device, size_t * free, size_t * total) {
    auto dispatcher = get_dispatcher(endpoint);
    auto request = std::make_shared<rpc_msg_get_device_memory_req>();
    request->device = device;
    rpc_msg_get_device_memory_rsp response;
    dispatcher->send(RPC_CMD_GET_DEVICE_MEMORY, request, sizeof(*request), &response, sizeof(response));
    *free = response.free_mem;
    *total = response.total_mem;
}

// RPC server-side implementation

struct rpc_resident_weights {
    struct range {
        uint64_t offset;
        uint64_t bytes;
        bool received = false;
    };

    explicit rpc_resident_weights(size_t byte_limit) : limit(byte_limit) {}

    const size_t limit;
    uint64_t next_lease = 0;
    uint64_t generation = 0;
    uint32_t device = 0;
    std::array<uint8_t, GGML_RPC_WEIGHT_KEY_SIZE> key{};
    std::vector<uint8_t> descriptors;
    std::vector<range> ranges;
    ggml_backend_buffer_ptr buffer;
    bool ready = false;
    uint64_t uploaded = 0;

    void discard() {
        buffer.reset();
        descriptors.clear();
        ranges.clear();
        ready = false;
        uploaded = 0;
    }
};

class rpc_server {
public:
    rpc_server(std::vector<ggml_backend_t> all_backends, const char * cache_dir, rpc_resident_weights & weights)
        : backends(std::move(all_backends)), cache_dir(cache_dir), weights(weights) {
        stored_graphs.resize(backends.size());
    }
    ~rpc_server();

    void hello(rpc_msg_hello_rsp & response);
    bool alloc_buffer(const rpc_msg_alloc_buffer_req & request, rpc_msg_alloc_buffer_rsp & response);
    bool acquire_weights(const std::vector<uint8_t> & input, std::vector<uint8_t> & output);
    bool publish_weights(uint64_t lease, rpc_publish_weights_rsp & response);
    bool get_alignment(const rpc_msg_get_alignment_req & request, rpc_msg_get_alignment_rsp & response);
    bool get_max_size(const rpc_msg_get_max_size_req & request, rpc_msg_get_max_size_rsp & response);
    bool buffer_get_base(const rpc_msg_buffer_get_base_req & request, rpc_msg_buffer_get_base_rsp & response);
    bool free_buffer(const rpc_msg_free_buffer_req & request);
    bool buffer_clear(const rpc_msg_buffer_clear_req & request);
    bool memset_tensor(const rpc_msg_memset_tensor_req & request);
    bool set_tensor(const std::vector<uint8_t> & input, bool cache);
    bool set_mask_prefix(const std::vector<uint8_t> & input);
    bool set_tensor_hash(const rpc_msg_set_tensor_hash_req & request, rpc_msg_set_tensor_hash_rsp & response);
    bool get_tensor(const rpc_msg_get_tensor_req & request, std::vector<uint8_t> & response);
    bool copy_tensor(const rpc_msg_copy_tensor_req & request, rpc_msg_copy_tensor_rsp & response);
    bool graph_cache_store(const std::vector<uint8_t> & input);
    bool graph_cache_run(const graph_cache_key & key);
    bool get_tensor_batch(const std::vector<uint8_t> & input, std::vector<uint8_t> & response);
    bool graph_compute(const std::vector<uint8_t> & input);
    bool graph_recompute(const rpc_msg_graph_recompute_req & request);
    bool timing_begin(const std::vector<uint8_t> & input);
    bool timing_finish(const rpc_timing_finish_req & request, std::vector<uint8_t> & response);
    bool profile_begin(const rpc_msg_profile_req & request);
    bool profile_end(const rpc_msg_profile_req & request, std::vector<uint8_t> & response);
    bool init_tensor(const rpc_msg_init_tensor_req & request);
    bool get_alloc_size(const rpc_msg_get_alloc_size_req & request, rpc_msg_get_alloc_size_rsp & response);
    bool get_device_memory(const rpc_msg_get_device_memory_req & request, rpc_msg_get_device_memory_rsp & response);

    struct stored_graph {
        std::vector<uint8_t>   buffer;
        ggml_cgraph          * graph;
    };

private:
    std::unique_ptr<uint8_t[]> mask_staging;
    size_t mask_capacity = 0;
    ggml_backend_buffer_t find_buffer(uint64_t handle) const;
    bool uses_resident_storage(const ggml_tensor * tensor) const;
    void release_weights();
    bool get_cached_file(uint64_t hash, std::vector<uint8_t> & data);
    ggml_tensor * deserialize_tensor(struct ggml_context * ctx, const rpc_tensor * tensor);
    ggml_tensor * create_node(uint64_t id,
                              struct ggml_context * ctx,
                              const std::unordered_map<uint64_t, const rpc_tensor*> & tensor_ptrs,
                              std::unordered_map<uint64_t, struct ggml_tensor*> & tensor_map);


    std::vector<ggml_backend_t> backends;
    const char * cache_dir;
    rpc_resident_weights & weights;
    uint64_t weight_lease = 0;
    std::unordered_set<ggml_backend_buffer_t> buffers;
    // store the last computed graph for each backend
    std::vector<stored_graph> stored_graphs;
    struct cached_graph {
        uint32_t device = UINT32_MAX;
        stored_graph state{};
    };
    std::array<cached_graph, graph_cache_slots> graph_cache;

    ggml_backend_t timing_backend = nullptr;
    ggml_backend_timing_finish_t timing_finish_fn = nullptr;
    using profile_clock = std::chrono::steady_clock;
    uint64_t profile_window = 0, profile_total = 0;
    uint32_t profile_capacity = 0;
    profile_clock::time_point profile_origin;
    std::vector<ggml_rpc_profile_record> profile_records;
    void profile_append(uint32_t device, ggml_cgraph * graph, bool reused, ggml_status status,
            profile_clock::time_point start, profile_clock::time_point compute_start);
};

bool rpc_server::timing_begin(const std::vector<uint8_t> & input) {
    if (timing_backend || input.size() < 2 * sizeof(uint32_t) || input.size() % sizeof(uint32_t)) {
        return false;
    }
    uint32_t device;
    memcpy(&device, input.data(), sizeof(device));
    if (device >= backends.size()) {
        return false;
    }
    std::vector<int> ends(input.size() / sizeof(uint32_t) - 1);
    for (size_t i = 0; i < ends.size(); ++i) {
        uint32_t value;
        memcpy(&value, input.data() + (i + 1) * sizeof(value), sizeof(value));
        if (!value || value > INT32_MAX || (i && value <= uint32_t(ends[i - 1]))) {
            return false;
        }
        ends[i] = int(value);
    }
    auto backend = backends[device];
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    if (!reg) {
        return true;
    }
    auto begin = (ggml_backend_timing_begin_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_timing_begin_v1");
    auto finish = (ggml_backend_timing_finish_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_timing_finish_v1");
    if (begin && finish && begin(backend, ends.data(), ends.size())) {
        timing_backend = backend;
        timing_finish_fn = finish;
    }
    return true;
}

bool rpc_server::timing_finish(const rpc_timing_finish_req & request, std::vector<uint8_t> & response) {
    if (request.device >= backends.size() || request.capacity > GGML_RPC_PROFILE_MAX_RECORDS ||
        (timing_backend && timing_backend != backends[request.device])) {
        return false;
    }
    uint32_t count = 0;
    std::vector<ggml_backend_timing_sample> samples(request.capacity);
    if (timing_backend) {
        count = timing_finish_fn(timing_backend, samples.data(), samples.size());
        timing_backend = nullptr;
    }
    response.resize(timing_response_size(request.capacity));
    memcpy(response.data(), &count, sizeof(count));
    if (count) {
        memcpy(response.data() + sizeof(count), samples.data(), count * sizeof(samples[0]));
    }
    return true;
}

bool rpc_server::profile_begin(const rpc_msg_profile_req & request) {
    if (profile_window || !request.window || !request.capacity || request.capacity > GGML_RPC_PROFILE_MAX_RECORDS || request.reserved) return false;
    profile_records.clear();
    profile_records.reserve(request.capacity);
    profile_window = request.window;
    profile_capacity = request.capacity;
    profile_total = 0;
    profile_origin = profile_clock::now();
    return true;
}

void rpc_server::profile_append(uint32_t device, ggml_cgraph * graph, bool reused, ggml_status status,
        profile_clock::time_point start, profile_clock::time_point compute_start) {
    if (!profile_window) return;
    const auto end = profile_clock::now();
    auto ns = [](auto duration) { return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count()); };
    if (profile_records.size() < profile_capacity) {
        profile_records.push_back({profile_total, ns(start-profile_origin), ns(compute_start-start), ns(end-compute_start),
            device, uint32_t(graph->n_nodes), uint32_t(reused), int32_t(status)});
    }
    ++profile_total;
}

bool rpc_server::profile_end(const rpc_msg_profile_req & request, std::vector<uint8_t> & response) {
    if (!profile_window || request.window != profile_window || request.capacity != profile_capacity || request.reserved) return false;
    response.assign(profile_response_size(profile_capacity), 0);
    rpc_msg_profile_header header{profile_window, profile_total, uint32_t(profile_records.size()), uint32_t(profile_total > profile_capacity)};
    memcpy(response.data(), &header, sizeof(header));
    if (!profile_records.empty()) memcpy(response.data() + sizeof(header), profile_records.data(), profile_records.size()*sizeof(ggml_rpc_profile_record));
    profile_window = 0;
    return true;
}

void rpc_server::hello(rpc_msg_hello_rsp & response) {
    response.major = RPC_PROTO_MAJOR_VERSION;
    response.minor = RPC_PROTO_MINOR_VERSION;
    response.patch = RPC_PROTO_PATCH_VERSION;
    LOG_DBG("[%s] version: %d.%d.%d\n", __func__, response.major, response.minor, response.patch);
}

bool rpc_server::get_alloc_size(const rpc_msg_get_alloc_size_req & request, rpc_msg_get_alloc_size_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft;
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead()*(1 + GGML_MAX_SRC),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr) {
        GGML_LOG_ERROR("Null tensor pointer passed to server get_alloc_size function.\n");
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (request.srcs[i].id != 0) {
            tensor->src[i] = deserialize_tensor(ctx, &request.srcs[i]);
        }
    }

    LOG_DBG("[%s] device: %d, buffer: %p, data: %p\n", __func__, dev_id, (void*)tensor->buffer, tensor->data);
    if (tensor->buffer == nullptr) {
        //No buffer allocated.
        buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    } else {
        buft = tensor->buffer->buft;
    }

    response.alloc_size = ggml_backend_buft_get_alloc_size(buft, tensor);

    return true;
}

ggml_backend_buffer_t rpc_server::find_buffer(uint64_t handle) const {
    if (weight_lease && handle == weight_lease) return weights.buffer.get();
    auto buffer = reinterpret_cast<ggml_backend_buffer_t>(handle);
    return buffers.count(buffer) ? buffer : nullptr;
}

bool rpc_server::uses_resident_storage(const ggml_tensor * tensor) const {
    return tensor && weights.buffer && tensor->buffer == weights.buffer.get();
}

void rpc_server::release_weights() {
    if (!weight_lease) return;
    ggml_backend_synchronize(backends[weights.device]);
    graph_cache = {};
    stored_graphs[weights.device].graph = nullptr;
    if (!weights.ready) weights.discard();
    weight_lease = 0;
}

bool rpc_server::acquire_weights(const std::vector<uint8_t> & input, std::vector<uint8_t> & output) {
    rpc_weights_req req{};
    if (input.size() < sizeof(req)) return false;
    memcpy(&req, input.data(), sizeof(req));
    if (!req.count || req.count > max_resident_tensors || req.device >= backends.size() ||
            input.size() != sizeof(req) + req.count * sizeof(rpc_weight_tensor)) return false;

    output.resize(sizeof(rpc_weights_rsp) + req.count * sizeof(uint64_t), 0);
    if (!weights.limit || weight_lease) return true;
    const auto * descriptors = input.data() + sizeof(req);
    const auto descriptor_size = input.size() - sizeof(req);
    auto backend = backends[req.device];
    size_t free_bytes, total_bytes;
    ggml_backend_dev_memory(ggml_backend_get_device(backend), &free_bytes, &total_bytes);
    if (req.reserve_bytes > free_bytes) return true;
    const bool hit = weights.ready;
    if (hit) {
        if (weights.device != req.device || memcmp(weights.key.data(), req.key, sizeof(req.key)) != 0 ||
                weights.descriptors.size() != descriptor_size ||
                memcmp(weights.descriptors.data(), descriptors, descriptor_size) != 0) return true;
    } else {
        auto buft = ggml_backend_get_default_buffer_type(backend);
        const uint64_t limit = std::min<uint64_t>({weights.limit, free_bytes - req.reserve_bytes,
                                                  ggml_backend_buft_get_max_size(buft)});
        const auto alignment = ggml_backend_buft_get_alignment(buft);
        ggml_context_ptr ctx{ggml_init({req.count * ggml_tensor_overhead(), nullptr, true})};
        if (!ctx) return true;
        std::vector<rpc_resident_weights::range> ranges;
        ranges.reserve(req.count);
        uint64_t bytes = 0;
        for (uint32_t i = 0; i < req.count; ++i) {
            rpc_weight_tensor desc;
            memcpy(&desc, descriptors + i * sizeof(desc), sizeof(desc));
            if (desc.type >= GGML_TYPE_COUNT || !memchr(desc.name, 0, sizeof(desc.name))) return true;
            const auto type = static_cast<ggml_type>(desc.type);
            const auto block = ggml_blck_size(type);
            if (block <= 0 || !desc.ne[0] || desc.ne[0] % block) return true;
            uint64_t logical = ggml_type_size(type) * (uint64_t(desc.ne[0]) / block);
            if (!logical || logical > limit) return true;
            int64_t shape[GGML_MAX_DIMS];
            for (unsigned dim = 0; dim < GGML_MAX_DIMS; ++dim) {
                shape[dim] = desc.ne[dim];
                if (!shape[dim] || shape[dim] > std::numeric_limits<int32_t>::max()) return true;
                if (dim) {
                    if (uint64_t(shape[dim]) > limit / logical) return true;
                    logical *= shape[dim];
                }
            }
            auto * tensor = ggml_new_tensor(ctx.get(), type, GGML_MAX_DIMS, shape);
            ggml_set_name(tensor, desc.name);
            const uint64_t size = ggml_backend_buft_get_alloc_size(buft, tensor);
            const uint64_t pad = (alignment - size % alignment) % alignment;
            if (size < logical || size > limit - bytes || pad > limit - bytes - size) return true;
            ranges.push_back({bytes, logical});
            bytes += size + pad;
        }
        ggml_backend_buffer_ptr buffer{ggml_backend_buft_alloc_buffer(buft, bytes)};
        if (!buffer) return true;
        const auto physical_bytes = ggml_backend_buffer_get_size(buffer.get());
        if (physical_bytes > limit) return true;
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto * base = static_cast<char *>(ggml_backend_buffer_get_base(buffer.get()));
        size_t i = 0;
        for (auto * tensor = ggml_get_first_tensor(ctx.get()); tensor; tensor = ggml_get_next_tensor(ctx.get(), tensor)) {
            if (ggml_backend_tensor_alloc(buffer.get(), tensor, base + ranges[i++].offset) != GGML_STATUS_SUCCESS ||
                    tensor->extra != nullptr) return true;
        }
        weights.buffer = std::move(buffer);
        weights.device = req.device;
        memcpy(weights.key.data(), req.key, sizeof(req.key));
        weights.descriptors.assign(descriptors, descriptors + descriptor_size);
        weights.ranges = std::move(ranges);
    }
    // Normal buffer IDs contain a worker pointer. The tagged lease belongs
    // only to this connection and changes at each acquisition.
    weight_lease = (uint64_t{1} << 63) | ++weights.next_lease;
    rpc_weights_rsp response{
        hit ? GGML_RPC_WEIGHT_HIT : GGML_RPC_WEIGHT_UPLOAD,
        weight_lease, reinterpret_cast<uint64_t>(ggml_backend_buffer_get_base(weights.buffer.get())),
        ggml_backend_buffer_get_size(weights.buffer.get()), weights.generation};
    memcpy(output.data(), &response, sizeof(response));
    for (size_t i = 0; i < weights.ranges.size(); ++i) {
        memcpy(output.data() + sizeof(response) + i * sizeof(uint64_t), &weights.ranges[i].offset, sizeof(uint64_t));
    }
    GGML_LOG_INFO("RPC resident weights: %s device=%u bytes=%" PRIu64 " generation=%" PRIu64 "\n",
        hit ? "hit" : "upload", req.device, response.bytes, response.generation);
    return true;
}

bool rpc_server::publish_weights(uint64_t lease, rpc_publish_weights_rsp & response) {
    if (!weight_lease || lease != weight_lease || weights.ready) return true;
    response.uploaded_bytes = weights.uploaded;
    if (std::any_of(weights.ranges.begin(), weights.ranges.end(), [](const auto & range) { return !range.received; })) {
        return true;
    }
    ggml_backend_synchronize(backends[weights.device]);
    weights.ready = true;
    ++weights.generation;
    response.published = 1;
    GGML_LOG_INFO("RPC resident weights: published device=%u uploaded=%" PRIu64 " generation=%" PRIu64 "\n",
        weights.device, weights.uploaded, weights.generation);
    return true;
}

bool rpc_server::alloc_buffer(const rpc_msg_alloc_buffer_req & request, rpc_msg_alloc_buffer_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, request.size);
    response.remote_ptr = 0;
    response.remote_size = 0;
    if (buffer != nullptr) {
        response.remote_ptr = reinterpret_cast<uint64_t>(buffer);
        response.remote_size = buffer->size;
        LOG_DBG("[%s] device: %d, size: %" PRIu64 " -> remote_ptr: %" PRIx64 ", remote_size: %" PRIu64 "\n",
            __func__, dev_id, request.size, response.remote_ptr, response.remote_size);
        buffers.insert(buffer);
    } else {
        LOG_DBG("[%s] device: %d, size: %" PRIu64 " -> failed\n", __func__, dev_id, request.size);
    }
    return true;
}

bool rpc_server::get_alignment(const rpc_msg_get_alignment_req & request, rpc_msg_get_alignment_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    size_t alignment = ggml_backend_buft_get_alignment(buft);
    LOG_DBG("[%s] device: %d, alignment: %lu\n", __func__, dev_id, alignment);
    response.alignment = alignment;
    return true;
}

bool rpc_server::get_max_size(const rpc_msg_get_max_size_req & request, rpc_msg_get_max_size_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    size_t max_size = ggml_backend_buft_get_max_size(buft);
    LOG_DBG("[%s] device: %d, max_size: %lu\n", __func__, dev_id, max_size);
    response.max_size = max_size;
    return true;
}

bool rpc_server::buffer_get_base(const rpc_msg_buffer_get_base_req & request, rpc_msg_buffer_get_base_rsp & response) {
    LOG_DBG("[%s] remote_ptr: %" PRIx64 "\n", __func__, request.remote_ptr);
    ggml_backend_buffer_t buffer = find_buffer(request.remote_ptr);
    if (!buffer) {
        GGML_LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    void * base = ggml_backend_buffer_get_base(buffer);
    response.base_ptr = reinterpret_cast<uint64_t>(base);
    return true;
}

bool rpc_server::free_buffer(const rpc_msg_free_buffer_req & request) {
    if (weight_lease && request.remote_ptr == weight_lease) {
        release_weights();
        return true;
    }
    LOG_DBG("[%s] remote_ptr: %" PRIx64 "\n", __func__, request.remote_ptr);
    ggml_backend_buffer_t buffer = reinterpret_cast<ggml_backend_buffer_t>(request.remote_ptr);
    if (buffers.find(buffer) == buffers.end()) {
        GGML_LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    graph_cache = {};
    ggml_backend_buffer_free(buffer);
    buffers.erase(buffer);
    return true;
}

bool rpc_server::buffer_clear(const rpc_msg_buffer_clear_req & request) {
    LOG_DBG("[%s] remote_ptr: %" PRIx64 ", value: %u\n", __func__, request.remote_ptr, request.value);
    ggml_backend_buffer_t buffer = reinterpret_cast<ggml_backend_buffer_t>(request.remote_ptr);
    if (buffers.find(buffer) == buffers.end()) {
        GGML_LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    ggml_backend_buffer_clear(buffer, request.value);
    return true;
}

bool rpc_server::memset_tensor(const rpc_msg_memset_tensor_req & request) {
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        GGML_LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }

    if (uses_resident_storage(tensor)) return false;
    const uint64_t tensor_size = ggml_nbytes(tensor);
    if (request.offset > tensor_size || request.size > tensor_size - request.offset) {
        GGML_LOG_ERROR("[%s] tensor region (offset=%" PRIu64 ", size=%" PRIu64 ") out of tensor bounds [0, %" PRIu64 ")\n",
                       __func__, request.offset, request.size, tensor_size);
        return false;
    }

    const uint64_t buffer_start = (uint64_t) ggml_backend_buffer_get_base(tensor->buffer);
    const uint64_t buffer_size = ggml_backend_buffer_get_size(tensor->buffer);
    if (request.tensor.data < buffer_start) {
        GGML_LOG_ERROR("[%s] tensor data before buffer start\n", __func__);
        return false;
    }
    const uint64_t data_offset = request.tensor.data - buffer_start;
    if (data_offset > buffer_size ||
        request.offset > buffer_size - data_offset ||
        request.size > buffer_size - data_offset - request.offset) {
        GGML_LOG_ERROR("[%s] tensor region out of buffer bounds\n", __func__);
        return false;
    }
    if (tensor->buffer->iface.memset_tensor == nullptr) {
        GGML_LOG_ERROR("[%s] memset not implemented by backend buffer\n", __func__);
        return false;
    }

    LOG_DBG("[%s] buffer: %p, data: %p, offset: %" PRIu64 ", size: %" PRIu64 ", value: %u\n",
            __func__, (void *) tensor->buffer, tensor->data, request.offset, request.size, request.value);
    ggml_backend_tensor_memset(tensor, request.value, request.offset, request.size);
    return true;
}

ggml_tensor * rpc_server::deserialize_tensor(struct ggml_context * ctx, const rpc_tensor * tensor) {
    // Validate tensor type before using it
    if (tensor->type >= GGML_TYPE_COUNT) {
        GGML_LOG_ERROR("[%s] invalid tensor type received: %u\n", __func__, tensor->type);
        return nullptr;
    }

    // Fix: Prevent division by zero if blck_size is 0 (e.g., deprecated types)
    if (ggml_blck_size((enum ggml_type)tensor->type) == 0) {
        GGML_LOG_ERROR("[%s] invalid tensor type received (blck_size is 0): %u\n", __func__, tensor->type);
        return nullptr;
    }

    ggml_tensor * result = ggml_new_tensor_4d(ctx, (ggml_type) tensor->type,
        tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]);

    // ggml_new_tensor_4d might fail if dimensions are invalid, although less likely to crash than invalid type
    if (result == nullptr) {
        GGML_LOG_ERROR("[%s] ggml_new_tensor_4d failed for type %u\n", __func__, tensor->type);
        return nullptr;
    }

    for (uint32_t i = 0; i < GGML_MAX_DIMS; i++) {
        result->nb[i] = tensor->nb[i];
    }
    result->buffer = find_buffer(tensor->buffer);

    if (result->buffer) {
        // require that the tensor data does not go beyond the buffer end
        uint64_t tensor_size = (uint64_t) ggml_nbytes(result);
        uint64_t buffer_start = (uint64_t) ggml_backend_buffer_get_base(result->buffer);
        uint64_t buffer_size = (uint64_t) ggml_backend_buffer_get_size(result->buffer);
        GGML_ASSERT(tensor->data + tensor_size >= tensor->data); // check for overflow
        GGML_ASSERT(tensor->data >= buffer_start && tensor->data + tensor_size <= buffer_start + buffer_size);
    }

    result->op = (ggml_op) tensor->op;
    for (uint32_t i = 0; i < GGML_MAX_OP_PARAMS / sizeof(int32_t); i++) {
        result->op_params[i] = tensor->op_params[i];
    }
    result->flags = tensor->flags;
    result->data = reinterpret_cast<void *>(tensor->data);
    ggml_set_name(result, tensor->name);
    return result;
}


bool rpc_server::set_mask_prefix(const std::vector<uint8_t> & input) {
    rpc_mask_prefix header;
    if (input.size() < sizeof(header)) {
        return false;
    }
    memcpy(&header, input.data(), sizeof(header));
    const auto & t = header.tensor;
    const uint32_t cols = header.cols;
    const uint32_t rows = header.rows;
    if ((t.type != GGML_TYPE_F32 && t.type != GGML_TYPE_F16) || cols < mask_min_cols || !rows ||
            cols != t.ne[0] || !t.ne[1] || !t.ne[2] || !t.ne[3] || t.name[GGML_MAX_NAME - 1]) {
        return false;
    }
    const size_t elem = t.type == GGML_TYPE_F32 ? 4 : 2;
    if (rows > mask_max_bytes / elem / cols || input.size() != sizeof(header) + rows * sizeof(uint32_t)) {
        return false;
    }
    const size_t size = elem * cols * rows;
    size_t stride = elem;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if ((t.ne[i] > 1 && t.nb[i] != stride) || t.ne[i] > size / stride) {
            return false;
        }
        stride *= t.ne[i];
    }
    auto buffer = find_buffer(t.buffer);
    if (stride != size || !buffer) {
        return false;
    }
    const auto base = reinterpret_cast<uint64_t>(ggml_backend_buffer_get_base(buffer));
    const size_t capacity = ggml_backend_buffer_get_size(buffer);
    if (size > capacity || t.data < base || t.data - base > capacity - size) {
        return false;
    }
    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead(), nullptr, true}));
    auto * tensor = deserialize_tensor(ctx.get(), &t);
    if (!tensor || uses_resident_storage(tensor) || ggml_nbytes(tensor) != size || !ggml_is_contiguous(tensor)) {
        return false;
    }
    auto count = [&](uint32_t r) {
        uint32_t keep;
        memcpy(&keep, input.data() + sizeof(header) + r * sizeof(keep), sizeof(keep));
        return keep;
    };
    for (uint32_t r = 0; r < rows; ++r) {
        if (count(r) > cols) {
            return false;
        }
    }
    if (mask_capacity < size) {
        mask_staging.reset();
        mask_staging.reset(new (std::nothrow) uint8_t[size]);
        mask_capacity = mask_staging ? size : 0;
        if (!mask_staging) {
            return false;
        }
    }
    for (uint32_t r = 0; r < rows; ++r) {
        auto * row = mask_staging.get() + elem * cols * r;
        const uint32_t keep = count(r);
        memset(row, 0, elem * keep);
        if (t.type == GGML_TYPE_F32) {
            std::fill_n(reinterpret_cast<uint32_t *>(row) + keep, cols - keep, 0xff800000u);
        } else {
            std::fill_n(reinterpret_cast<uint16_t *>(row) + keep, cols - keep, 0xfc00u);
        }
    }
    ggml_backend_tensor_set(tensor, mask_staging.get(), 0, size);
    return true;
}

bool rpc_server::set_tensor(const std::vector<uint8_t> & input, bool cache) {
    // serialization format: | rpc_tensor | offset (8 bytes) | data (size bytes) |
    if (input.size() < sizeof(rpc_tensor) + sizeof(uint64_t)) {
        return false;
    }
    const rpc_tensor * in_tensor = (const rpc_tensor *)input.data();
    uint64_t offset;
    memcpy(&offset, input.data() + sizeof(rpc_tensor), sizeof(offset));
    const size_t size = input.size() - sizeof(rpc_tensor) - sizeof(offset);

    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, in_tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        GGML_LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }
    LOG_DBG("[%s] buffer: %p, data: %p, offset: %" PRIu64 ", size: %zu\n", __func__, (void*)tensor->buffer, tensor->data, offset, size);

    if (uses_resident_storage(tensor)) {
        if (weights.ready || offset || cache || in_tensor->view_src || size != ggml_nbytes(tensor)) return false;
        const auto base = reinterpret_cast<uint64_t>(ggml_backend_buffer_get_base(tensor->buffer));
        const auto at = in_tensor->data - base;
        auto range = std::lower_bound(weights.ranges.begin(), weights.ranges.end(), at,
            [](const auto & entry, uint64_t position) { return entry.offset < position; });
        if (range == weights.ranges.end() || range->offset != at || range->bytes != size || range->received) return false;
        rpc_weight_tensor desc;
        memcpy(&desc, weights.descriptors.data() + (range - weights.ranges.begin()) * sizeof(desc), sizeof(desc));
        if (desc.type != in_tensor->type || memcmp(desc.ne, in_tensor->ne, sizeof(desc.ne)) ||
                memcmp(desc.name, in_tensor->name, sizeof(desc.name)) || !ggml_is_contiguous(tensor)) return false;
        const auto * data = input.data() + sizeof(rpc_tensor) + sizeof(offset);
        ggml_backend_tensor_set(tensor, data, 0, size);
        range->received = true;
        weights.uploaded += size;
        return true;
    }

    // sanitize tensor->data
    {
        const size_t p0 = (size_t) ggml_backend_buffer_get_base(tensor->buffer);
        const size_t p1 = p0 + ggml_backend_buffer_get_size(tensor->buffer);

        if (in_tensor->data + offset < p0 || in_tensor->data + offset >= p1 || size > (p1 - in_tensor->data - offset)) {
            GGML_LOG_ERROR("[%s] tensor data region (data=0x%" PRIx64 ", offset=%" PRIu64 ", size=%zu) out of buffer bounds [0x%zx, 0x%zx)\n",
                           __func__, in_tensor->data, offset, size, p0, p1);
            return false;
        }
    }

    const void * data = input.data() + sizeof(rpc_tensor) + sizeof(offset);
    if (cache && cache_dir && size > HASH_THRESHOLD) {
        uint64_t hash = fnv_hash((const uint8_t*)data, size);
        char hash_str[17];
        snprintf(hash_str, sizeof(hash_str), "%016" PRIx64, hash);
        // save to cache_dir/hash_str
        fs::path cache_file = fs::path(cache_dir) / hash_str;
        std::ofstream ofs(cache_file, std::ios::binary);
        ofs.write((const char *)data, size);
        GGML_LOG_INFO("[%s] saved to '%s'\n", __func__, cache_file.string().c_str());
    }
    ggml_backend_tensor_set(tensor, data, offset, size);
    return true;
}

bool rpc_server::get_cached_file(uint64_t hash, std::vector<uint8_t> & data) {
    if (!cache_dir) {
        return false;
    }
    char hash_str[17];
    snprintf(hash_str, sizeof(hash_str), "%016" PRIx64, hash);
    fs::path cache_file = fs::path(cache_dir) / hash_str;
    std::error_code ec;
    if (!fs::exists(cache_file, ec)) {
        return false;
    }
    std::ifstream ifs(cache_file, std::ios::binary);
    ifs.seekg(0, std::ios::end);
    size_t size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    data.resize(size);
    ifs.read((char *)data.data(), size);
    return true;
}

bool rpc_server::set_tensor_hash(const rpc_msg_set_tensor_hash_req & request, rpc_msg_set_tensor_hash_rsp & response)
{
    std::vector<uint8_t> cached_file;
    if (!get_cached_file(request.hash, cached_file)) {
        response.result = 0;
        return true;
    }
    size_t size = cached_file.size();
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        GGML_LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }
    if (uses_resident_storage(tensor)) return false;
    LOG_DBG("[%s] buffer: %p, data: %p, offset: %" PRIu64 ", size: %zu, hash: %" PRIx64 "\n",
            __func__, (void*)tensor->buffer, tensor->data, request.offset, size, request.hash);

    // sanitize tensor->data
    {
        const size_t p0 = (size_t) ggml_backend_buffer_get_base(tensor->buffer);
        const size_t p1 = p0 + ggml_backend_buffer_get_size(tensor->buffer);

        if (request.tensor.data + request.offset < p0
         || request.tensor.data + request.offset >= p1
         || size > (p1 - request.tensor.data - request.offset)) {
            GGML_LOG_ERROR("[%s] tensor data region (data=0x%" PRIx64 ", offset=%" PRIu64 ", size=%zu, hash=0x%" PRIx64 ") out of buffer bounds [0x%zx, 0x%zx)\n",
                           __func__, request.tensor.data, request.offset, size, request.hash, p0, p1);
            return false;
        }
    }
    ggml_backend_tensor_set(tensor, cached_file.data(), request.offset, size);
    response.result = 1;
    return true;
}

bool rpc_server::init_tensor(const rpc_msg_init_tensor_req & request) {
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr) {
        GGML_LOG_ERROR("Null tensor pointer passed to server init_tensor function.\n");
        return false;
    }
    if (uses_resident_storage(tensor)) return false;
    LOG_DBG("[%s] buffer: %p, data: %p\n", __func__, (void*)tensor->buffer, tensor->data);
    // Call the backend's buffer_init_tensor function
    ggml_backend_buffer_t buffer = tensor->buffer;
    if (buffer && buffer->iface.init_tensor) {
        buffer->iface.init_tensor(buffer, tensor);
    } else {
        if (!buffer) {
            GGML_LOG_ERROR("Tensor with null buffer passed to init_tensor function\n");
        }
    }

    if (tensor->extra != nullptr) {
        // This pointer can either be passed around client/server, or probably better stored server-side and kept track of.
        // Currently unimplemented.
        GGML_LOG_ERROR("tensor->extra populated by the backend, this is currently unsupported.\n");
        return false;
    }

    return true;
}

bool rpc_server::get_tensor(const rpc_msg_get_tensor_req & request, std::vector<uint8_t> & response) {
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        GGML_LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }
    LOG_DBG("[%s] buffer: %p, data: %p, offset: %" PRIu64 ", size: %" PRIu64 "\n", __func__, (void*)tensor->buffer, tensor->data, request.offset, request.size);

    // sanitize tensor->data
    {
        const size_t p0 = (size_t) ggml_backend_buffer_get_base(tensor->buffer);
        const size_t p1 = p0 + ggml_backend_buffer_get_size(tensor->buffer);

        if (request.tensor.data + request.offset < p0 ||
            request.tensor.data + request.offset >= p1 ||
            request.size > (p1 - request.tensor.data - request.offset)) {
                GGML_LOG_ERROR("[%s] requested tensor region (data=0x%" PRIx64 ", offset=%" PRIu64 ", size=%" PRIu64 ") out of buffer bounds [0x%zx, 0x%zx)\n",
                               __func__, request.tensor.data, request.offset, request.size, p0, p1);
                return false;
        }
    }

    response.resize(request.size, 0);
    ggml_backend_tensor_get(tensor, response.data(), request.offset, request.size);
    return true;
}

bool rpc_server::get_tensor_batch(const std::vector<uint8_t> & input, std::vector<uint8_t> & response) {
    const size_t count = input.size() / sizeof(rpc_msg_get_tensor_req);
    if (count < 2 || count > readback_max_items || input.size() % sizeof(rpc_msg_get_tensor_req)) {
        return false;
    }
    std::array<rpc_msg_get_tensor_req, readback_max_items> requests;
    memcpy(requests.data(), input.data(), input.size());
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        if (!requests[i].size || requests[i].size > readback_max_bytes - total) {
            return false;
        }
        total += requests[i].size;
    }
    response.reserve(total);
    std::vector<uint8_t> slice;
    for (size_t i = 0; i < count; ++i) {
        if (!get_tensor(requests[i], slice)) {
            return false;
        }
        response.insert(response.end(), slice.begin(), slice.end());
    }
    return true;
}

bool rpc_server::copy_tensor(const rpc_msg_copy_tensor_req & request, rpc_msg_copy_tensor_rsp & response) {
    struct ggml_init_params params {
        /*.mem_size   =*/ 2*ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * src = deserialize_tensor(ctx, &request.src);
    ggml_tensor * dst = deserialize_tensor(ctx, &request.dst);
    if (src == nullptr || dst == nullptr || src->buffer == nullptr || dst->buffer == nullptr) {
        GGML_LOG_ERROR("[%s] error deserializing tensors\n", __func__);
        return false;
    }

    if (uses_resident_storage(dst)) return false;
    uint64_t src_size   = (uint64_t) ggml_nbytes(src);
    uint64_t dst_data   = (uint64_t) dst->data;
    uint64_t dst_base   = (uint64_t) ggml_backend_buffer_get_base(dst->buffer);
    uint64_t dst_buf_sz = (uint64_t) ggml_backend_buffer_get_size(dst->buffer);

    if (dst_data + src_size > dst_base + dst_buf_sz) {
        GGML_LOG_ERROR("[%s] out-of-bounds write in rpc_server::copy_tensor:\n"
                         "    write range : [0x%" PRIx64 ", 0x%" PRIx64 "]\n"
                         "    buffer base: [0x%" PRIx64 ", 0x%" PRIx64 "]\n",
                         __func__,
                         dst_data,
                         dst_data + src_size,
                         dst_base,
                         dst_base + dst_buf_sz);
        return false;
    }

    LOG_DBG("[%s] src->buffer: %p, dst->buffer: %p\n",
            __func__, (void*) src->buffer, (void*) dst->buffer);

    response.result = ggml_backend_buffer_copy_tensor(src, dst);
    return true;
}

ggml_tensor * rpc_server::create_node(uint64_t id,
                                      struct ggml_context * ctx,
                                      const std::unordered_map<uint64_t, const rpc_tensor*> & tensor_ptrs,
                                      std::unordered_map<uint64_t, struct ggml_tensor*> & tensor_map) {
    if (tensor_map.find(id) != tensor_map.end()) {
        return tensor_map[id];
    }
    // Safely find the tensor pointer
    auto it_ptr = tensor_ptrs.find(id);
    if (it_ptr == tensor_ptrs.end()) {
        return nullptr;
    }
    const rpc_tensor * tensor = it_ptr->second;

    struct ggml_tensor * result = deserialize_tensor(ctx, tensor);
    if (result == nullptr) {
        return nullptr;
    }
    if (result->buffer == nullptr && result->data != nullptr) {
        GGML_LOG_ERROR("[%s] invalid data ptr", __func__);
        return nullptr;
    }
    tensor_map[id] = result;
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        // Check if the source ID is 0 before calling create_node recursively
        if (tensor->src[i] == 0) {
            result->src[i] = nullptr;
        } else {
            result->src[i] = create_node(tensor->src[i], ctx, tensor_ptrs, tensor_map);
            // If the recursive call failed for a non-zero ID, propagate the error
            if (result->src[i] == nullptr) {
                GGML_LOG_ERROR("[%s] failed to create source node %d (src_id=%" PRIu64 ") for node id %" PRIu64 "\n",
                               __func__, i, tensor->src[i], id);
                // Must return nullptr to signal failure up the call stack
                return nullptr;
            }
        }
    }

    // Handle view_src similarly
    if (tensor->view_src == 0) {
        result->view_src = nullptr;
    } else {
        result->view_src = create_node(tensor->view_src, ctx, tensor_ptrs, tensor_map);
        // If the recursive call failed for a non-zero ID, propagate the error
        if (result->view_src == nullptr) {
            GGML_LOG_ERROR("[%s] failed to create view_src node (view_src_id=%" PRIu64 ") for node id %" PRIu64 "\n",
                           __func__, tensor->view_src, id);
            // Must return nullptr to signal failure up the call stack
            return nullptr;
        }
    }
    result->view_offs = tensor->view_offs;
    if (result->view_src && (uses_resident_storage(result) || uses_resident_storage(result->view_src))) {
        const auto source = reinterpret_cast<uint64_t>(result->view_src->data);
        if (result->buffer != result->view_src->buffer || tensor->data < source ||
                tensor->data - source != tensor->view_offs) return nullptr;
    }
    return result;
}

bool rpc_server::graph_compute(const std::vector<uint8_t> & input) {
    const auto profile_start = profile_window ? profile_clock::now() : profile_clock::time_point{};
    // serialization format:
    // | device (4 bytes) | n_nodes (4 bytes) | nodes (n_nodes * sizeof(uint64_t) | n_tensors (4 bytes) | tensors (n_tensors * sizeof(rpc_tensor)) |
    if (input.size() < 2*sizeof(uint32_t)) {
        return false;
    }
    const uint8_t * src = input.data();
    uint32_t device;
    memcpy(&device, src, sizeof(device));
    src += sizeof(device);
    if (device >= backends.size()) {
        return false;
    }
    uint32_t n_nodes;
    memcpy(&n_nodes, src, sizeof(n_nodes));
    src += sizeof(n_nodes);
    if (input.size() < 2*sizeof(uint32_t) + n_nodes*sizeof(uint64_t) + sizeof(uint32_t)) {
        return false;
    }
    const uint64_t * nodes = (const uint64_t *)src;
    src += n_nodes*sizeof(uint64_t);
    uint32_t n_tensors;
    memcpy(&n_tensors, src, sizeof(n_tensors));
    src += sizeof(n_tensors);
    if (input.size() < 2*sizeof(uint32_t) + n_nodes*sizeof(uint64_t) + sizeof(uint32_t) + n_tensors*sizeof(rpc_tensor)) {
        return false;
    }
    const rpc_tensor * tensors = (const rpc_tensor *)src;
    LOG_DBG("[%s] device: %u, n_nodes: %u, n_tensors: %u\n", __func__, device, n_nodes, n_tensors);

    size_t buf_size = ggml_tensor_overhead()*(n_nodes + n_tensors) + ggml_graph_overhead_custom(n_nodes, false);
    if (stored_graphs[device].buffer.size() < buf_size) {
        stored_graphs[device].buffer.resize(buf_size);
    }
    struct ggml_init_params params = {
        /*.mem_size   =*/ buf_size,
        /*.mem_buffer =*/ stored_graphs[device].buffer.data(),
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, n_nodes, false);
    graph->n_nodes = n_nodes;
    std::unordered_map<uint64_t, const rpc_tensor*> tensor_ptrs;
    tensor_ptrs.reserve(n_tensors);
    for (uint32_t i = 0; i < n_tensors; i++) {
        tensor_ptrs.emplace(tensors[i].id, &tensors[i]);
    }
    std::unordered_map<uint64_t, ggml_tensor*> tensor_map;
    tensor_map.reserve(n_nodes);
    for (uint32_t i = 0; i < n_nodes; i++) {
        int64_t id;
        memcpy(&id, &nodes[i], sizeof(id));
        graph->nodes[i] = create_node(id, ctx, tensor_ptrs, tensor_map);

        // Check if create_node failed for a *non-zero* ID.
        // If id was 0, create_node returning nullptr is expected.
        // If id was non-zero and create_node returned nullptr, it indicates a deserialization error.
        if (graph->nodes[i] == nullptr && id != 0) {
            GGML_LOG_ERROR("[%s] failed to create graph node %d (id=%" PRId64 ")\n", __func__, i, id);
            return false;
        }
        const auto * node = graph->nodes[i];
        if (node && weight_lease) {
            const auto reject = [&](const ggml_tensor * tensor, const char * reason) {
                const auto op = static_cast<unsigned>(node->op);
                GGML_LOG_ERROR("[graph_compute] op %s node \"%s\", tensor \"%s\": %s\n",
                    op < GGML_OP_COUNT ? ggml_op_name(node->op) : "unknown", node->name, tensor->name, reason);
                return false;
            };
            const bool resident_available = weights.ready && device == weights.device;
            const auto readonly_op = node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW ||
                node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE;
            if (uses_resident_storage(node)) {
                if (!resident_available) return reject(node, "resident storage is unavailable on this device");
                if (!readonly_op) return reject(node, "resident output must be read-only");
            }
            for (int source = 0; source < GGML_MAX_SRC; ++source) {
                const auto * input_tensor = node->src[source];
                if (!uses_resident_storage(input_tensor)) continue;
                if (!resident_available) return reject(input_tensor, "resident storage is unavailable on this device");
                switch (node->op) {
                    case GGML_OP_NONE:
                    case GGML_OP_VIEW:
                    case GGML_OP_RESHAPE:
                    case GGML_OP_PERMUTE:
                    case GGML_OP_TRANSPOSE:
                    case GGML_OP_MUL_MAT:
                    case GGML_OP_MUL_MAT_ID:
                    case GGML_OP_MUL:
                    case GGML_OP_ADD:
                    case GGML_OP_RMS_NORM:
                    case GGML_OP_GET_ROWS:
                    case GGML_OP_CONT:
                    case GGML_OP_SCALE:
                        break;
                    case GGML_OP_DUP:
                        // DUP reads src[0]. Its output was checked above.
                        if (source == 0) break;
                        [[fallthrough]];
                    default:
                        return reject(input_tensor, "resident input role is not allowed");
                }
            }
        }
        if (graph->nodes[i] != nullptr) {
            const size_t hash_pos = ggml_hash_insert(&graph->visited_hash_set, graph->nodes[i]);
            graph->use_counts[hash_pos] = tensor_ptrs.at(id)->use_count;
        }
    }
    const auto compute_start = profile_window ? profile_clock::now() : profile_clock::time_point{};
    ggml_status status = ggml_backend_graph_compute(backends[device], graph);
    profile_append(device, graph, false, status, profile_start, compute_start);
    if (status != GGML_STATUS_SUCCESS) {
        return false;
    }
    stored_graphs[device].graph = graph;
    return true;
}

bool rpc_server::graph_recompute(const rpc_msg_graph_recompute_req & request) {
    const auto profile_start = profile_window ? profile_clock::now() : profile_clock::time_point{};
    uint32_t device = request.device;
    if (device >= backends.size()) {
        return false;
    }
    if (stored_graphs[device].graph == nullptr) {
        return false;
    }
    ggml_cgraph * graph = stored_graphs[device].graph;
    LOG_DBG("[%s] device: %u\n", __func__, device);
    const auto compute_start = profile_window ? profile_clock::now() : profile_clock::time_point{};
    ggml_status status = ggml_backend_graph_compute(backends[device], graph);
    profile_append(device, graph, true, status, profile_start, compute_start);
    return status == GGML_STATUS_SUCCESS;
}

bool rpc_server::graph_cache_store(const std::vector<uint8_t> & input) {
    if (input.size() < sizeof(graph_cache_key) + sizeof(uint32_t) ||
        input.size() > sizeof(graph_cache_key) + graph_cache_max_wire) {
        return false;
    }
    graph_cache_key key;
    uint32_t wire_device;
    memcpy(&key, input.data(), sizeof(key));
    memcpy(&wire_device, input.data() + sizeof(key), sizeof(wire_device));
    if (key.slot >= graph_cache.size() || key.device >= backends.size() || key.device != wire_device) {
        return false;
    }
    auto & entry = graph_cache[key.slot];
    entry.device = key.device;
    std::swap(stored_graphs[key.device], entry.state);
    const std::vector<uint8_t> graph(input.begin() + sizeof(key), input.end());
    const bool ok = graph_compute(graph);
    std::swap(stored_graphs[key.device], entry.state);
    return ok;
}

bool rpc_server::graph_cache_run(const graph_cache_key & key) {
    if (key.slot >= graph_cache.size() || key.device >= backends.size()) {
        return false;
    }
    auto & entry = graph_cache[key.slot];
    if (entry.device != key.device || !entry.state.graph) {
        return false;
    }
    std::swap(stored_graphs[key.device], entry.state);
    const bool ok = graph_recompute({key.device});
    std::swap(stored_graphs[key.device], entry.state);
    return ok;
}

bool rpc_server::get_device_memory(const rpc_msg_get_device_memory_req & request, rpc_msg_get_device_memory_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    size_t free, total;
    ggml_backend_dev_t dev = ggml_backend_get_device(backends[dev_id]);
    ggml_backend_dev_memory(dev, &free, &total);
    response.free_mem = free;
    response.total_mem = total;
    LOG_DBG("[%s] device: %u, free_mem: %" PRIu64 ", total_mem: %" PRIu64 "\n", __func__, dev_id, response.free_mem, response.total_mem);
    return true;
}

rpc_server::~rpc_server() {
    if (timing_backend) {
        timing_finish_fn(timing_backend, nullptr, 0);
    }
    release_weights();
    for (auto buffer : buffers) {
        ggml_backend_buffer_free(buffer);
    }
}

static void rpc_serve_client(const std::vector<ggml_backend_t> & backends, const char * cache_dir,
                             rpc_resident_weights & weights, socket_ptr sock) {
    rpc_server server(backends, cache_dir, weights);
    uint8_t cmd;
    if (!sock->recv_data(&cmd, 1)) {
        return;
    }
    if (cmd != RPC_CMD_HELLO) {
        GGML_LOG_ERROR("Expected HELLO command, update client\n");
        return;
    }

    // Read input_size and validate protocol version
    uint64_t hello_input_size;
    if (!sock->recv_data(&hello_input_size, sizeof(hello_input_size))) {
        return;
    }

    if (hello_input_size != sizeof(rpc_msg_hello_req)) {
        GGML_LOG_ERROR("HELLO request size mismatch (%zu vs %zu) — client needs upgrade to protocol v%d.x\n",
                       (size_t)hello_input_size, sizeof(rpc_msg_hello_req), RPC_PROTO_MAJOR_VERSION);
        return;
    }

    rpc_msg_hello_req req = {};
    if (!sock->recv_data(&req, sizeof(req))) {
        return;
    }

    rpc_msg_hello_rsp rsp = {};
    server.hello(rsp);
    // Advertise server transport capabilities based on client's caps
    sock->get_caps(rsp.conn_caps);
    if (!send_msg(sock, &rsp, sizeof(rsp))) {
        return;
    }

    // Activate transport upgrade using client's caps
    sock->update_caps(req.conn_caps);
    while (true) {
        if (!sock->recv_data(&cmd, 1)) {
            break;
        }
        if (cmd >= RPC_CMD_COUNT) {
            // fail fast if the command is invalid
            GGML_LOG_ERROR("Unknown command: %d\n", cmd);
            break;
        }
        switch (cmd) {
            case RPC_CMD_HELLO: {
                // HELLO command is handled above
                return;
            }
            case RPC_CMD_DEVICE_COUNT: {
                if (!recv_msg(sock, nullptr, 0)) {
                    return;
                }
                rpc_msg_device_count_rsp response;
                response.device_count = backends.size();
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_ALLOC_BUFFER: {
                rpc_msg_alloc_buffer_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_alloc_buffer_rsp response;
                if (!server.alloc_buffer(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_ALLOC_POLICY: {
                uint32_t device;
                if (!recv_msg(sock, &device, sizeof(device)) || device >= backends.size()) {
                    return;
                }
                auto backend = backends[device];
                auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
                uint32_t flags = RPC_POLICY_MASK_PREFIX;
                if (ggml_backend_get_default_buffer_type(backend) == ggml_backend_cpu_buffer_type() ||
                        (reg && strcmp(ggml_backend_reg_name(reg), "CANN") == 0)) {
                    flags |= RPC_ALLOC_POLICY_EXACT_F32;
                }
                if (!send_msg(sock, &flags, sizeof(flags))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_ALLOC_SIZE: {
                rpc_msg_get_alloc_size_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_alloc_size_rsp response;
                if (!server.get_alloc_size(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_ALIGNMENT: {
                rpc_msg_get_alignment_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_alignment_rsp response;
                if (!server.get_alignment(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_MAX_SIZE: {
                rpc_msg_get_max_size_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_max_size_rsp response;
                if (!server.get_max_size(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_BUFFER_GET_BASE: {
                rpc_msg_buffer_get_base_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_buffer_get_base_rsp response;
                if (!server.buffer_get_base(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_FREE_BUFFER: {
                rpc_msg_free_buffer_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                if (!server.free_buffer(request)) {
                    return;
                }
                break;
            }
            case RPC_CMD_BUFFER_CLEAR: {
                rpc_msg_buffer_clear_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                if (!server.buffer_clear(request)) {
                    return;
                }
                break;
            }
            case RPC_CMD_MEMSET_TENSOR: {
                rpc_msg_memset_tensor_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                if (!server.memset_tensor(request)) {
                    return;
                }
                break;
            }
            case RPC_CMD_SET_MASK_PREFIX: {
                std::vector<uint8_t> input;
                if (!recv_msg(sock, input, mask_max_wire) || !server.set_mask_prefix(input)) {
                    return;
                }
                break;
            }
            case RPC_CMD_SET_TENSOR:
            case RPC_CMD_SET_TENSOR_NO_CACHE: {
                std::vector<uint8_t> input;
                if (!recv_msg(sock, input)) {
                    return;
                }
                if (!server.set_tensor(input, cmd == RPC_CMD_SET_TENSOR)) {
                    return;
                }
                break;
            }
            case RPC_CMD_SET_TENSOR_HASH: {
                rpc_msg_set_tensor_hash_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_set_tensor_hash_rsp response;
                if (!server.set_tensor_hash(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_INIT_TENSOR: {
                rpc_msg_init_tensor_req request;
                if (!recv_msg(sock, &request,sizeof(request))) {
                    return;
                }
                if (!server.init_tensor(request)) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_TENSOR: {
                rpc_msg_get_tensor_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                std::vector<uint8_t> response;
                if (!server.get_tensor(request, response)) {
                    return;
                }
                if (!send_msg(sock, response.data(), response.size())) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_TENSOR_BATCH: {
                std::vector<uint8_t> input, response;
                if (!recv_msg(sock, input, readback_max_items * sizeof(rpc_msg_get_tensor_req)) ||
                    !server.get_tensor_batch(input, response) ||
                    !send_msg(sock, response.data(), response.size())) {
                    return;
                }
                break;
            }
            case RPC_CMD_COPY_TENSOR: {
                rpc_msg_copy_tensor_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_copy_tensor_rsp response;
                if (!server.copy_tensor(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GRAPH_CACHE_STORE: {
                std::vector<uint8_t> input;
                if (!recv_msg(sock, input, sizeof(graph_cache_key) + graph_cache_max_wire) ||
                    !server.graph_cache_store(input)) {
                    return;
                }
                break;
            }
            case RPC_CMD_GRAPH_CACHE_RUN: {
                graph_cache_key key;
                if (!recv_msg(sock, &key, sizeof(key)) || !server.graph_cache_run(key)) {
                    return;
                }
                break;
            }
            case RPC_CMD_GRAPH_COMPUTE: {
                std::vector<uint8_t> input;
                if (!recv_msg(sock, input)) {
                    return;
                }
                if (!server.graph_compute(input)) {
                    return;
                }
                break;
            }
            case RPC_CMD_GRAPH_RECOMPUTE: {
                rpc_msg_graph_recompute_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                if (!server.graph_recompute(request)) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_DEVICE_MEMORY: {
                rpc_msg_get_device_memory_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_device_memory_rsp response;
                if (!server.get_device_memory(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_PROFILE_BEGIN: {
                rpc_msg_profile_req request;
                if (!recv_msg(sock, &request, sizeof(request)) || !server.profile_begin(request)) return;
                break;
            }
            case RPC_CMD_PROFILE_END: {
                rpc_msg_profile_req request;
                std::vector<uint8_t> response;
                if (!recv_msg(sock, &request, sizeof(request)) || !server.profile_end(request, response)) return;
                if (!send_msg(sock, response.data(), response.size())) return;
                break;
            }
            case RPC_CMD_TIMING_BEGIN: {
                std::vector<uint8_t> input;
                const size_t limit = (GGML_RPC_PROFILE_MAX_RECORDS + 1) * sizeof(uint32_t);
                if (!recv_msg(sock, input, limit) || !server.timing_begin(input)) return;
                break;
            }
            case RPC_CMD_TIMING_FINISH: {
                rpc_timing_finish_req request;
                std::vector<uint8_t> response;
                if (!recv_msg(sock, &request, sizeof(request)) || !server.timing_finish(request, response) ||
                    !send_msg(sock, response.data(), response.size())) return;
                break;
            }
            case RPC_CMD_ACQUIRE_WEIGHTS: {
                std::vector<uint8_t> input, output;
                const size_t limit = sizeof(rpc_weights_req) + max_resident_tensors * sizeof(rpc_weight_tensor);
                if (!recv_msg(sock, input, limit) || !server.acquire_weights(input, output) ||
                        !send_msg(sock, output.data(), output.size())) return;
                break;
            }
            case RPC_CMD_PUBLISH_WEIGHTS: {
                rpc_msg_free_buffer_req request;
                rpc_publish_weights_rsp response{};
                if (!recv_msg(sock, &request, sizeof(request)) ||
                        !server.publish_weights(request.remote_ptr, response) ||
                        !send_msg(sock, &response, sizeof(response))) return;
                break;
            }
            default: {
                GGML_LOG_ERROR("Unknown command: %d\n", cmd);
                return;
            }
        }
    }
}

void ggml_backend_rpc_start_server(const char * endpoint, const char * cache_dir,
                                   size_t n_threads, size_t n_devices, ggml_backend_dev_t * devices) {
    if (n_devices == 0 || devices == nullptr) {
        fprintf(stderr, "Invalid arguments to ggml_backend_rpc_start_server\n");
        return;
    }
    std::vector<ggml_backend_t> backends;
    printf("Starting RPC server v%d.%d.%d\n",
        RPC_PROTO_MAJOR_VERSION,
        RPC_PROTO_MINOR_VERSION,
        RPC_PROTO_PATCH_VERSION);
    printf("  endpoint       : %s\n", endpoint);
    printf("  local cache    : %s\n", cache_dir ? cache_dir : "n/a");
    printf("Devices:\n");
    for (size_t i = 0; i < n_devices; i++) {
        auto dev = devices[i];
        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);
        printf("  %s: %s (%zu MiB, %zu MiB free)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
               total / 1024 / 1024, free / 1024 / 1024);
        auto backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            fprintf(stderr, "Failed to create backend for device %s\n", dev->iface.get_name(dev));
            return;
        }
        backends.push_back(backend);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg) {
            auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (ggml_backend_set_n_threads_fn) {
                ggml_backend_set_n_threads_fn(backend, n_threads);
            }
        }
    }

    std::string host;
    int port;
    if (!parse_endpoint(endpoint, host, port)) {
        return;
    }

#ifdef GGML_RPC_RDMA
    printf("  transport      : TCP (RDMA auto-negotiate enabled)\n");
#else
    printf("  transport      : TCP\n");
#endif // GGML_RPC_RDMA
    if (!rpc_transport_init()) {
        fprintf(stderr, "Failed to initialize RPC transport\n");
        return;
    }
    auto server_socket = socket_t::create_server(host.c_str(), port);
    if (server_socket == nullptr) {
        fprintf(stderr, "Failed to create server socket\n");
        return;
    }
    size_t weight_limit = 0;
    if (const char * limit = std::getenv("GGML_RPC_RESIDENT_WEIGHT_BYTES")) {
        const auto * end = limit + strlen(limit);
        const auto parsed = std::from_chars(limit, end, weight_limit);
        if (parsed.ec != std::errc{} || parsed.ptr != end) {
            fprintf(stderr, "Invalid GGML_RPC_RESIDENT_WEIGHT_BYTES\n");
            rpc_transport_shutdown();
            for (auto backend : backends) ggml_backend_free(backend);
            return;
        }
    }
    rpc_resident_weights weights(weight_limit);
    printf("  resident weights: %zu bytes (0 disables)\n", weight_limit);
    while (true) {
        auto client_socket = server_socket->accept();
        if (client_socket == nullptr) {
            fprintf(stderr, "Failed to accept client connection\n");
            return;
        }
        printf("Accepted client connection\n");
        fflush(stdout);
        rpc_serve_client(backends, cache_dir, weights, client_socket);
        printf("Client connection closed\n");
        fflush(stdout);
    }
    weights.discard();
    rpc_transport_shutdown();
    for (auto backend : backends) {
        ggml_backend_free(backend);
    }
}

static const char * ggml_backend_rpc_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ctx->name.c_str();
}

static const char * ggml_backend_rpc_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ctx->description.c_str();
}

static void ggml_backend_rpc_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    ggml_backend_rpc_get_device_memory(ctx->endpoint.c_str(), ctx->device, free, total);
}

static enum ggml_backend_dev_type ggml_backend_rpc_device_get_type(ggml_backend_dev_t dev) {
    // TODO: obtain value from the server
    return GGML_BACKEND_DEVICE_TYPE_GPU;

    GGML_UNUSED(dev);
}

static void ggml_backend_rpc_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_rpc_device_get_name(dev);
    props->description = ggml_backend_rpc_device_get_description(dev);
    props->type        = ggml_backend_rpc_device_get_type(dev);
    ggml_backend_rpc_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ true,
        /* .mmap_support          = */ true,
    };
}

static ggml_backend_t ggml_backend_rpc_device_init(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ggml_backend_rpc_init(ctx->endpoint.c_str(), ctx->device);

    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_rpc_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ggml_backend_rpc_buffer_type(ctx->endpoint.c_str(), ctx->device);

    GGML_UNUSED(dev);
}

static bool ggml_backend_rpc_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);
    GGML_UNUSED(op);
    //TODO: call the remote backend and cache the results
    return true;
}

static bool ggml_backend_rpc_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (!buft || buft->iface.get_name != ggml_backend_rpc_buffer_type_name) {
        return false;
    }
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    ggml_backend_rpc_device_context * dev_ctx = (ggml_backend_rpc_device_context *)dev->context;
    return buft_ctx->endpoint == dev_ctx->endpoint && buft_ctx->device == dev_ctx->device;
}

static ggml_backend_event_t ggml_backend_rpc_device_event_new(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;
    auto dispatcher = get_dispatcher(ctx->endpoint);
    return dispatcher->event_new(dev);
}

static void ggml_backend_rpc_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;
    auto dispatcher = get_dispatcher(ctx->endpoint);
    dispatcher->event_free(event);
}

static void ggml_backend_rpc_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;
    auto dispatcher = get_dispatcher(ctx->endpoint);
    dispatcher->event_synchronize(event);
}

static const struct ggml_backend_device_i ggml_backend_rpc_device_i = {
    /* .get_name             = */ ggml_backend_rpc_device_get_name,
    /* .get_description      = */ ggml_backend_rpc_device_get_description,
    /* .get_memory           = */ ggml_backend_rpc_device_get_memory,
    /* .get_type             = */ ggml_backend_rpc_device_get_type,
    /* .get_props            = */ ggml_backend_rpc_device_get_props,
    /* .init_backend         = */ ggml_backend_rpc_device_init,
    /* .get_buffer_type      = */ ggml_backend_rpc_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ ggml_backend_rpc_device_supports_op,
    /* .supports_buft        = */ ggml_backend_rpc_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ ggml_backend_rpc_device_event_new,
    /* .event_free           = */ ggml_backend_rpc_device_event_free,
    /* .event_synchronize    = */ ggml_backend_rpc_device_event_synchronize,
};

// backend reg interface

struct ggml_backend_rpc_reg_context {
    std::string                     name;
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_rpc_reg_get_name(ggml_backend_reg_t reg) {
    ggml_backend_rpc_reg_context * ctx = (ggml_backend_rpc_reg_context *)reg->context;
    return ctx ? ctx->name.c_str() : "RPC";
}

static size_t ggml_backend_rpc_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_rpc_reg_context * ctx = (ggml_backend_rpc_reg_context *)reg->context;
    return ctx ? ctx->devices.size() : 0;
}

static ggml_backend_dev_t ggml_backend_rpc_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_rpc_reg_context * ctx = (ggml_backend_rpc_reg_context *)reg->context;
    if (ctx == nullptr) {
        GGML_ABORT("The RPC backend does not have enumerated devices - use ggml_backend_rpc_add_server instead");
    } else {
        GGML_ASSERT(index < ctx->devices.size());
        return ctx->devices[index];
    }
}

static bool rpc_has_optimized_transport(ggml_backend_t backend) {
    const auto * ctx = static_cast<const ggml_backend_rpc_context *>(backend->context);
    return ctx->dispatcher->supports_batch_readback() && ctx->dispatcher->supports_graph_cache();
}

static void * ggml_backend_rpc_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    if (std::strcmp(name, "ggml_backend_rpc_add_server") == 0) {
        return (void *)ggml_backend_rpc_add_server;
    }
    if (std::strcmp(name, "ggml_backend_rpc_start_server") == 0) {
        return (void *)ggml_backend_rpc_start_server;
    }
    if (std::strcmp(name, "ggml_backend_rpc_has_optimized_transport") == 0) return (void *) rpc_has_optimized_transport;
    if (std::strcmp(name, "ggml_backend_rpc_copy_batch") == 0) return (void *) rpc_copy_batch;
    if (std::strcmp(name, "ggml_backend_timing_begin_v1") == 0) return (void *) rpc_timing_begin;
    if (std::strcmp(name, "ggml_backend_timing_finish_v1") == 0) return (void *) rpc_timing_finish;
    return NULL;

    GGML_UNUSED(reg);
}

static const struct ggml_backend_reg_i ggml_backend_rpc_reg_i = {
    /* .get_name         = */ ggml_backend_rpc_reg_get_name,
    /* .get_device_count = */ ggml_backend_rpc_reg_get_device_count,
    /* .get_device       = */ ggml_backend_rpc_reg_get_device,
    /* .get_proc_address = */ ggml_backend_rpc_get_proc_address,
};

ggml_backend_reg_t ggml_backend_rpc_reg(void) {
    static struct ggml_backend_reg ggml_backend_rpc_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_rpc_reg_i,
        /* .context     = */ NULL,
    };

    return &ggml_backend_rpc_reg;
}

static uint32_t ggml_backend_rpc_get_device_count(const char * endpoint) {
    auto dispatcher = get_dispatcher(endpoint);
    rpc_msg_device_count_rsp response;
    dispatcher->send(RPC_CMD_DEVICE_COUNT, nullptr, 0, &response, sizeof(response));
    return response.device_count;
}

static const ggml_backend_reg_i ggml_backend_rpc_reg_interface = {
    /* .get_name          = */ ggml_backend_rpc_reg_get_name,
    /* .get_device_count  = */ ggml_backend_rpc_reg_get_device_count,
    /* .get_device        = */ ggml_backend_rpc_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_rpc_get_proc_address,
};

ggml_backend_reg_t ggml_backend_rpc_add_server(const char * endpoint) {
    static std::unordered_map<std::string, ggml_backend_reg_t> reg_map;
    static std::mutex mutex;
    static uint32_t dev_id = 0;
    std::lock_guard<std::mutex> lock(mutex);
    if (reg_map.find(endpoint) != reg_map.end()) {
        return reg_map[endpoint];
    }
    uint32_t dev_count = ggml_backend_rpc_get_device_count(endpoint);
    if (dev_count == 0) {
        return nullptr;
    }
    ggml_backend_rpc_reg_context * ctx = new ggml_backend_rpc_reg_context;
    ctx->name = "RPC[" + std::string(endpoint) + "]";
    for (uint32_t ind = 0; ind < dev_count; ind++) {
        std::string dev_name = "RPC" + std::to_string(dev_id);
        std::string dev_desc = std::string(endpoint);
        ggml_backend_rpc_device_context * dev_ctx = new ggml_backend_rpc_device_context {
            /* .endpoint    = */    endpoint,
            /* .device      = */    ind,
            /* .name        = */    dev_name,
            /* .description = */    dev_desc,
            /* .last_graph_uid = */ 0,
        };

        ggml_backend_dev_t dev = new ggml_backend_device {
            /* .iface   = */ ggml_backend_rpc_device_i,
            /* .reg     = */ ggml_backend_rpc_reg(),
            /* .context = */ dev_ctx,
        };
        ctx->devices.push_back(dev);
        dev_id++;
    }
    ggml_backend_reg_t reg = new ggml_backend_reg {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_rpc_reg_interface,
        /* .context     = */ ctx
    };
    reg_map[endpoint] = reg;
    return reg;
}


GGML_BACKEND_DL_IMPL(ggml_backend_rpc_reg)
