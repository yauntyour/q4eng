#pragma once
// Minimal safetensors index + memory-mapped shard access for the Qwen4 engine.
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "nlohmann/json.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace q4eng {

enum class DType { BF16, F16, F32, F8E4M3, F8E5M2, I64, I32, U8, I8, Unknown };

inline DType dtype_from_string(const std::string& s) {
    if (s == "BF16") return DType::BF16;
    if (s == "F16") return DType::F16;
    if (s == "F32") return DType::F32;
    if (s == "F8_E4M3") return DType::F8E4M3;
    if (s == "F8_E5M2") return DType::F8E5M2;
    if (s == "I64") return DType::I64;
    if (s == "I32") return DType::I32;
    if (s == "U8") return DType::U8;
    if (s == "I8") return DType::I8;
    return DType::Unknown;
}

inline size_t dtype_size(DType t) {
    switch (t) {
        case DType::BF16: case DType::F16: return 2;
        case DType::F32: case DType::I32: return 4;
        case DType::I64: return 8;
        case DType::F8E4M3: case DType::F8E5M2: case DType::U8: case DType::I8: return 1;
        default: return 0;
    }
}

inline const char* dtype_name(DType t) {
    switch (t) {
        case DType::BF16: return "BF16";
        case DType::F16: return "F16";
        case DType::F32: return "F32";
        case DType::F8E4M3: return "F8_E4M3";
        case DType::F8E5M2: return "F8_E5M2";
        case DType::I64: return "I64";
        case DType::I32: return "I32";
        case DType::U8: return "U8";
        case DType::I8: return "I8";
        default: return "UNKNOWN";
    }
}

inline float bf16_to_f32(uint16_t v) {
    uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct TensorInfo {
    std::string name;
    DType dtype = DType::Unknown;
    std::vector<int64_t> shape;
    uint64_t file_offset = 0;  // absolute byte offset of tensor data within shard file
    uint64_t nbytes = 0;
    int shard = -1;

    uint64_t numel() const {
        uint64_t n = 1;
        for (int64_t d : shape) n *= static_cast<uint64_t>(d);
        return n;
    }
};

class MappedFile {
public:
    static std::shared_ptr<MappedFile> open(const std::filesystem::path& path) {
        std::shared_ptr<MappedFile> mf(new MappedFile());
        mf->path_ = path;
#ifdef _WIN32
        mf->hfile_ = CreateFileW(path.wstring().c_str(), GENERIC_READ,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (mf->hfile_ == INVALID_HANDLE_VALUE) throw std::runtime_error("open failed: " + path.string());
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(mf->hfile_, &li)) throw std::runtime_error("size failed: " + path.string());
        mf->size_ = static_cast<uint64_t>(li.QuadPart);
        mf->hmap_ = CreateFileMappingW(mf->hfile_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mf->hmap_) throw std::runtime_error("mmap failed: " + path.string());
        mf->base_ = static_cast<const uint8_t*>(MapViewOfFile(mf->hmap_, FILE_MAP_READ, 0, 0, 0));
        if (!mf->base_) throw std::runtime_error("view failed: " + path.string());
#else
        mf->fd_ = ::open(path.c_str(), O_RDONLY);
        if (mf->fd_ < 0) throw std::runtime_error("open failed: " + path.string());
        mf->size_ = static_cast<uint64_t>(::lseek(mf->fd_, 0, SEEK_END));
        mf->base_ = static_cast<const uint8_t*>(
            ::mmap(nullptr, mf->size_, PROT_READ, MAP_PRIVATE, mf->fd_, 0));
        if (mf->base_ == MAP_FAILED) throw std::runtime_error("mmap failed: " + path.string());
#endif
        return mf;
    }

    ~MappedFile() {
#ifdef _WIN32
        if (base_) UnmapViewOfFile(base_);
        if (hmap_) CloseHandle(hmap_);
        if (hfile_ != INVALID_HANDLE_VALUE) CloseHandle(hfile_);
#else
        if (base_) ::munmap(const_cast<uint8_t*>(base_), size_);
        if (fd_ >= 0) ::close(fd_);
#endif
    }

    const uint8_t* base() const { return base_; }
    uint64_t size() const { return size_; }

    // Bulk sequential read with an explicit offset (avoids per-page mmap faults).
    // Uses one handle per calling thread so OpenMP staging can run in parallel.
    bool pread_bulk(uint64_t off, void* dst, size_t n) const {
#ifdef _WIN32
        thread_local std::unordered_map<const MappedFile*, HANDLE> tls;
        auto it = tls.find(this);
        if (it == tls.end()) {
            HANDLE h = CreateFileW(path_.wstring().c_str(), GENERIC_READ,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                   OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
            if (h == INVALID_HANDLE_VALUE) return false;
            it = tls.emplace(this, h).first;
        }
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(off);
        ov.OffsetHigh = static_cast<DWORD>(off >> 32);
        DWORD got = 0;
        if (!ReadFile(it->second, dst, static_cast<DWORD>(n), &got, &ov)) {
            DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) return false;
            if (!GetOverlappedResult(it->second, &ov, &got, TRUE)) return false;
        }
        return got == n;
#else
        size_t done = 0;
        while (done < n) {
            ssize_t r = ::pread(fd_, static_cast<uint8_t*>(dst) + done, n - done, off + done);
            if (r <= 0) return false;
            done += static_cast<size_t>(r);
        }
        return true;
#endif
    }

private:
    MappedFile() = default;
    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0;
    std::filesystem::path path_;
#ifdef _WIN32
    HANDLE hfile_ = INVALID_HANDLE_VALUE;
    HANDLE hmap_ = nullptr;
#else
    int fd_ = -1;
#endif
};

class TensorStore {
public:
    // Loads config.json + model.safetensors.index.json + all shard headers, then mmaps shards.
    void open(const std::filesystem::path& model_dir) {
        dir_ = model_dir;
        load_json_file(model_dir / "config.json", config_);
        std::filesystem::path meta_path = model_dir / "meta.json";
        if (std::filesystem::exists(meta_path)) {
            nlohmann::json meta;
            load_json_file(meta_path, meta);
            if (meta.value("format", std::string()) == "q4e-1") {
                open_q4e(meta);
                return;
            }
        }
        nlohmann::json index;
        load_json_file(model_dir / "model.safetensors.index.json", index);
        const auto& weight_map = index.at("weight_map");

        std::vector<std::string> shard_names;
        std::unordered_map<std::string, int> shard_id;
        for (auto it = weight_map.begin(); it != weight_map.end(); ++it) {
            const std::string file = it.value().get<std::string>();
            if (!shard_id.count(file)) {
                shard_id[file] = static_cast<int>(shard_names.size());
                shard_names.push_back(file);
            }
        }

        files_.resize(shard_names.size());
        file_names_ = shard_names;
        for (size_t i = 0; i < shard_names.size(); ++i) {
            const auto path = model_dir / shard_names[i];
            files_[i] = MappedFile::open(path);
            parse_shard_header(i, path, files_[i]->size());
        }
        // Every tensor mentioned by the index must have been found.
        for (auto it = weight_map.begin(); it != weight_map.end(); ++it) {
            if (!tensors_.count(it.key())) {
                throw std::runtime_error("tensor missing from shard headers: " + it.key());
            }
        }
    }

    const nlohmann::json& config() const { return config_; }
    const std::filesystem::path& dir() const { return dir_; }
    const std::vector<std::string>& file_names() const { return file_names_; }
    const std::vector<std::shared_ptr<MappedFile>>& files() const { return files_; }
    const std::unordered_map<std::string, TensorInfo>& tensors() const { return tensors_; }

    const TensorInfo& info(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("unknown tensor: " + name);
        return it->second;
    }
    bool has(const std::string& name) const { return tensors_.count(name) != 0; }

    const uint8_t* data(const std::string& name) const {
        const auto& ti = info(name);
        return files_[ti.shard]->base() + ti.file_offset;
    }

    // Read a byte range without copying through the file API (mmap-backed).
    const uint8_t* data_at(const TensorInfo& ti, uint64_t byte_offset) const {
        return files_[ti.shard]->base() + ti.file_offset + byte_offset;
    }

    bool is_q4e() const { return q4e_; }
    const nlohmann::json& q4e_meta() const { return q4e_meta_; }

private:
    void open_q4e(const nlohmann::json& meta) {
        q4e_ = true;
        q4e_meta_ = meta;
        // Collect files referenced by the tensor table.
        std::vector<std::string> names;
        std::unordered_map<std::string, int> id;
        for (auto it = meta.at("tensors").begin(); it != meta.at("tensors").end(); ++it) {
            const std::string f = it.value().at("file").get<std::string>();
            if (!id.count(f)) { id[f] = (int)names.size(); names.push_back(f); }
        }
        files_.resize(names.size());
        file_names_ = names;
        for (size_t i = 0; i < names.size(); ++i) {
            files_[i] = MappedFile::open(dir_ / names[i]);
        }
        for (auto it = meta.at("tensors").begin(); it != meta.at("tensors").end(); ++it) {
            const auto& v = it.value();
            TensorInfo ti;
            ti.name = it.key();
            ti.dtype = dtype_from_string(v.at("dtype").get<std::string>());
            ti.shape = v.at("shape").get<std::vector<int64_t>>();
            ti.file_offset = v.at("offset").get<uint64_t>();
            ti.nbytes = v.at("nbytes").get<uint64_t>();
            ti.shard = id.at(v.at("file").get<std::string>());
            tensors_.emplace(ti.name, std::move(ti));
        }
    }

    static void load_json_file(const std::filesystem::path& path, nlohmann::json& out) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + path.string());
        out = nlohmann::json::parse(f);
    }

    void parse_shard_header(int shard, const std::filesystem::path& path, uint64_t file_size) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + path.string());
        uint64_t header_len = 0;
        f.read(reinterpret_cast<char*>(&header_len), 8);
        if (!f || header_len > (64ull << 20)) throw std::runtime_error("bad header length: " + path.string());
        std::string header(header_len, '\0');
        f.read(header.data(), static_cast<std::streamsize>(header_len));
        if (!f) throw std::runtime_error("truncated header: " + path.string());

        nlohmann::json j = nlohmann::json::parse(header);
        uint64_t max_end = 0;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            const auto& v = it.value();
            TensorInfo ti;
            ti.name = it.key();
            ti.dtype = dtype_from_string(v.at("dtype").get<std::string>());
            ti.shape = v.at("shape").get<std::vector<int64_t>>();
            const auto& offs = v.at("data_offsets");
            uint64_t begin = offs.at(0).get<uint64_t>();
            uint64_t end = offs.at(1).get<uint64_t>();
            ti.file_offset = 8 + header_len + begin;
            ti.nbytes = end - begin;
            ti.shard = shard;
            max_end = std::max(max_end, end);
            if (!tensors_.emplace(ti.name, std::move(ti)).second) {
                throw std::runtime_error("duplicate tensor: " + it.key());
            }
        }
        if (8 + header_len + max_end != file_size) {
            throw std::runtime_error("shard size mismatch: " + path.string());
        }
    }

    bool q4e_ = false;
    nlohmann::json q4e_meta_;
    std::filesystem::path dir_;
    nlohmann::json config_;
    std::vector<std::string> file_names_;
    std::vector<std::shared_ptr<MappedFile>> files_;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

}  // namespace q4eng
