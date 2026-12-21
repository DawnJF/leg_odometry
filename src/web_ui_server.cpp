#include "leg_odometry/web_ui_server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstring>
#include <chrono>
#include <fstream>
#include <stdexcept>

namespace {
bool sendAll(int fd, const char* data, size_t size) {
    while (size > 0) {
        const ssize_t written = send(fd, data, size, MSG_NOSIGNAL);
        if (written <= 0) return false;
        data += written;
        size -= static_cast<size_t>(written);
    }
    return true;
}

bool sendAll(int fd, const std::string& value) {
    return sendAll(fd, value.data(), value.size());
}
}

WebUiServer::WebUiServer(const std::string& host, int port, const std::string& html_path)
    : host_(host), port_(port) {
    std::ifstream input(html_path);
    if (!input) throw std::runtime_error("cannot open " + html_path);
    index_html_ = std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
    server_fd_ = socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd_ < 0) throw std::runtime_error("cannot create Web UI socket");
    int enabled = 1;
    setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR, &enabled, sizeof(enabled));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = host == "0.0.0.0" ? INADDR_ANY : inet_addr(host.c_str());
    address.sin_port = htons(static_cast<uint16_t>(port));
    if (address.sin_addr.s_addr == INADDR_NONE && host != "255.255.255.255") {
        close();
        throw std::runtime_error("invalid Web UI address " + host);
    }
    if (bind(server_fd_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
        const std::string error = std::strerror(errno);
        close();
        throw std::runtime_error("cannot bind Web UI: " + error);
    }
    if (listen(server_fd_, 16) < 0) {
        close();
        throw std::runtime_error("cannot listen Web UI");
    }
    socklen_t length = sizeof(address);
    if (getsockname(server_fd_, reinterpret_cast<sockaddr*>(&address), &length) == 0) {
        port_ = ntohs(address.sin_port);
    }
    accept_thread_ = std::thread(&WebUiServer::acceptLoop, this);
}

WebUiServer::~WebUiServer() {
    close();
}

std::string WebUiServer::url() const {
    return "http://" + (host_ == "0.0.0.0" ? std::string("127.0.0.1") : host_) + ":" + std::to_string(port_) + "/";
}

void WebUiServer::broadcast(const std::string& payload) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_) return;
    history_.push_back(payload);
    for (const auto& client : clients_) {
        std::lock_guard<std::mutex> client_lock(client->mutex);
        if (client->queue.size() < 128) client->queue.push_back(payload);
        client->condition.notify_one();
    }
}

void WebUiServer::acceptLoop() {
    while (true) {
        const int fd = accept(server_fd_, nullptr, nullptr);
        if (fd < 0) {
            if (closed_) return;
            continue;
        }
        std::string request;
        request.resize(8192);
        const ssize_t size = recv(fd, request.data(), request.size(), 0);
        if (size <= 0) {
            ::close(fd);
            continue;
        }
        request.resize(static_cast<size_t>(size));
        if (request.find("GET /stream ") == 0) {
            const std::string headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\nConnection: keep-alive\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
            if (!sendAll(fd, headers) || !sendAll(fd, "retry: 3000\n\n")) {
                ::close(fd);
                continue;
            }
            auto client = std::make_shared<Client>();
            client->fd = fd;
            std::vector<std::string> history;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (closed_) {
                    ::close(fd);
                    return;
                }
                history = history_;
                clients_.push_back(client);
            }
            std::thread(&WebUiServer::clientLoop, this, client, std::move(history)).detach();
        } else {
            const std::string headers = "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
                "Content-Length: " + std::to_string(index_html_.size()) + "\r\nConnection: close\r\n\r\n";
            sendAll(fd, headers);
            sendAll(fd, index_html_);
            ::close(fd);
        }
    }
}

void WebUiServer::clientLoop(const std::shared_ptr<Client>& client, const std::vector<std::string>& history) {
    bool alive = true;
    for (const auto& item : history) {
        if (!sendAll(client->fd, item)) {
            alive = false;
            break;
        }
    }
    while (alive) {
        std::string item;
        {
            std::unique_lock<std::mutex> lock(client->mutex);
            client->condition.wait_for(lock, std::chrono::seconds(1), [&] {
                return client->closed || !client->queue.empty();
            });
            if (client->closed) break;
            if (client->queue.empty()) item = ": keep-alive\n\n";
            else {
                item = std::move(client->queue.front());
                client->queue.pop_front();
            }
        }
        alive = sendAll(client->fd, item);
    }
    ::close(client->fd);
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = clients_.begin(); it != clients_.end(); ++it) {
        if (it->get() == client.get()) {
            clients_.erase(it);
            break;
        }
    }
}

void WebUiServer::close() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_) return;
    closed_ = true;
    if (server_fd_ >= 0) {
        shutdown(server_fd_, SHUT_RDWR);
        ::close(server_fd_);
        server_fd_ = -1;
    }
    for (const auto& client : clients_) {
        std::lock_guard<std::mutex> client_lock(client->mutex);
        client->closed = true;
        client->condition.notify_all();
        shutdown(client->fd, SHUT_RDWR);
    }
    if (accept_thread_.joinable()) accept_thread_.join();
}
