#pragma once

#include "types.hpp"
#include <crow.h>
#include <thread>
#include <mutex>
#include <unordered_set>
#include <string>

class WebsocketServer {
public:
    WebsocketServer(const std::string& host, int port);
    ~WebsocketServer();

    void start();
    void stop();
    void broadcast(const std::string& message);

private:
    std::string m_host;
    int m_port;
    crow::SimpleApp m_app;
    std::thread m_server_thread;
    
    std::mutex m_mtx;
    std::unordered_set<crow::websocket::connection*> m_clients;
};
