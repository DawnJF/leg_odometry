#pragma once

#include <condition_variable>
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class WebUiServer {
public:
    WebUiServer(const std::string& host, int port, const std::string& html_path);
    ~WebUiServer();
    void broadcast(const std::string& payload);
    void close();
    std::string url() const;

private:
    struct Client {
        int fd = -1;
        std::deque<std::string> queue;
        std::condition_variable condition;
        std::mutex mutex;
        bool closed = false;
    };

    void acceptLoop();
    void clientLoop(const std::shared_ptr<Client>& client, const std::vector<std::string>& history);
    std::string host_;
    int port_;
    int server_fd_ = -1;
    std::string index_html_;
    std::vector<std::string> history_;
    std::vector<std::shared_ptr<Client>> clients_;
    std::mutex mutex_;
    std::thread accept_thread_;
    std::atomic<bool> closed_{false};
};
