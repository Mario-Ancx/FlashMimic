#pragma once

#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace spdlog
{

struct MockLogEntry
{
    std::string level;
    std::string fmt;
    std::string rendered;
};

inline std::mutex& mock_log_mutex()
{
    static std::mutex mtx;
    return mtx;
}

inline std::vector<MockLogEntry>& mock_logs()
{
    static std::vector<MockLogEntry> logs;
    return logs;
}

inline void clear_mock_logs()
{
    std::lock_guard<std::mutex> lock(mock_log_mutex());
    mock_logs().clear();
}

namespace detail
{
inline void append_args(std::ostringstream&) {}

template <typename T, typename... Rest>
inline void append_args(std::ostringstream& oss, const T& first, const Rest&... rest)
{
    oss << " | " << first;
    append_args(oss, rest...);
}

template <typename... Args>
inline void record(const char* level, const char* fmt, const Args&... args)
{
    std::ostringstream oss;
    oss << fmt;
    append_args(oss, args...);
    std::lock_guard<std::mutex> lock(mock_log_mutex());
    mock_logs().push_back({level, fmt, oss.str()});
}
}  // namespace detail

template <typename... Args>
inline void info(const char* fmt, const Args&... args)
{
    detail::record("INFO", fmt, args...);
}

template <typename... Args>
inline void warn(const char* fmt, const Args&... args)
{
    detail::record("WARN", fmt, args...);
}

template <typename... Args>
inline void error(const char* fmt, const Args&... args)
{
    detail::record("ERROR", fmt, args...);
}

}  // namespace spdlog
