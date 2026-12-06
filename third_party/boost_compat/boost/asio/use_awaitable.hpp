#pragma once
#ifndef ASIO_STANDALONE
#define ASIO_STANDALONE
#endif
#include <asio.hpp>
#include <system_error>
namespace boost {
namespace system {
using error_code = std::error_code;
using system_error = std::system_error;
}  // namespace system
namespace asio = ::asio;
}  // namespace boost
