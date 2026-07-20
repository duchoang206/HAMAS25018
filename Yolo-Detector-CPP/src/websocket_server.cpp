#include "websocket_server.hpp"

WebsocketServer::WebsocketServer(const std::string& host, int port)
    : m_host(host), m_port(port) {
    
    CROW_ROUTE(m_app, "/ws/slot-states")
        .websocket(&m_app)
        .onopen([&](crow::websocket::connection& conn) {
            std::lock_guard<std::mutex> _(m_mtx);
            m_clients.insert(&conn);
        })
        .onclose([&](crow::websocket::connection& conn, const std::string& reason) {
            std::lock_guard<std::mutex> _(m_mtx);
            m_clients.erase(&conn);
        })
        .onmessage([&](crow::websocket::connection& /*conn*/, const std::string& data, bool is_binary) {
            // Echo or handle incoming ws messages if needed
        });
        
    CROW_ROUTE(m_app, "/health")
        ([](){
            return "{\"status\":\"online\"}";
        });
}

WebsocketServer::~WebsocketServer() {
    stop();
}

void WebsocketServer::start() {
    m_server_thread = std::thread([this]() {
        m_app.bindaddr(m_host).port(m_port).multithreaded().run();
    });
}

void WebsocketServer::stop() {
    m_app.stop();
    if (m_server_thread.joinable()) {
        m_server_thread.join();
    }
}

void WebsocketServer::broadcast(const std::string& message) {
    std::lock_guard<std::mutex> _(m_mtx);
    for (auto* conn : m_clients) {
        conn->send_text(message);
    }
}
