#include <core/exceptions.hpp>
#include <sstream>

namespace rmagine {

Exception::Exception(const std::string &msg) : std::runtime_error(msg.c_str()) {
  m_msg = msg;
}

Exception::Exception(const std::string &msg, const char *file, const char *func,
                     int line)
    : std::runtime_error(msg.c_str()) {
  std::ostringstream ss;
  ss << "\t" << msg << "\n";
  ss << "- File:\t\t'" << file << "'\n";
  ss << "- Location:\t" << func << "\n";
  ss << "- Line:\t\t" << line;
  m_msg = ss.str();
}

const char *Exception::what() const throw() { return m_msg.c_str(); }

Exception::~Exception() throw() {}

HipException::HipException(const std::string &msg) : Exception(msg) {}

HipException::HipException(const std::string &msg, const char *file,
                             const char *func, int line)
    : Exception(msg, file, func, line) {}

HipException::~HipException() throw() {}

} // namespace rmagine
