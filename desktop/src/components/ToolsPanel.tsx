import { useState } from "react";
import { IconRefresh } from "./Icons";
import type { AgentToolsResponse } from "../types/assistant";

interface ToolsPanelProps {
  toolsOverview: AgentToolsResponse | null;
  onRefresh: () => void;
}

export function ToolsPanel({ toolsOverview, onRefresh }: ToolsPanelProps) {
  const [filterQuery, setFilterQuery] = useState("");
  const servers = toolsOverview?.servers ?? [];
  const tools = toolsOverview?.tools ?? [];
  const normalizedQuery = filterQuery.trim().toLowerCase();

  const filteredTools = normalizedQuery
    ? tools.filter(
        (tool) =>
          tool.name.toLowerCase().includes(normalizedQuery) ||
          tool.description.toLowerCase().includes(normalizedQuery) ||
          tool.server.toLowerCase().includes(normalizedQuery)
      )
    : tools;

  return (
    <div className="panel-body">
      <div className="panel-scroll">
        <div className="panel-sections">
          <div className="panel-section">
            <div className="section-header">
              <span className="section-title">Trạng thái MCP Integrations</span>
              <div className="stage-group">
                <span className="status-pill">
                  <span
                    className={`status-dot ${
                      toolsOverview?.enabled ? "online" : "offline"
                    }`}
                  />
                  {toolsOverview?.enabled ? "MCP Đang bật" : "MCP Đang tắt"}
                </span>
                <button
                  type="button"
                  className="btn btn-icon-label"
                  onClick={onRefresh}
                >
                  <IconRefresh size={13} />
                  <span>Làm mới</span>
                </button>
              </div>
            </div>
            <div className="muted-text">
              Built-in tools:{" "}
              <strong>{toolsOverview?.builtin_enabled ? "Bật" : "Tắt"}</strong> ·
              Tổng tools khả dụng: <strong>{tools.length}</strong>
            </div>
          </div>

          <div className="panel-section">
            <div className="section-header">
              <span className="section-title">
                MCP Servers ({servers.length})
              </span>
            </div>
            {servers.length === 0 ? (
              <div className="muted-text">
                Chưa cấu hình MCP server bên ngoài (đang dùng built-in tools).
              </div>
            ) : (
              <div className="item-stack">
                {servers.map((srv) => (
                  <div key={srv.name} className="list-item">
                    <div className="list-item-main">
                      <div className="list-item-title-row">
                        <strong>{srv.name}</strong>
                        <span className="status-pill">
                          <span
                            className={`status-dot ${
                              srv.connected ? "online" : "offline"
                            }`}
                          />
                          {srv.connected ? "Connected" : "Disconnected"}
                        </span>
                      </div>
                      <span className="muted-text">
                        Transport: {srv.transport} · {srv.tool_count} tools
                        {srv.error ? ` · ${srv.error}` : ""}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="panel-section">
            <div className="section-header">
              <span className="section-title">
                Danh sách Tools ({filteredTools.length})
              </span>
            </div>
            {tools.length > 4 && (
              <input
                className="input"
                placeholder="Lọc nhanh tool theo tên hoặc mô tả..."
                value={filterQuery}
                onChange={(e) => setFilterQuery(e.target.value)}
              />
            )}
            {filteredTools.length === 0 ? (
              <div className="muted-text">Không có tool nào phù hợp.</div>
            ) : (
              <div className="item-stack">
                {filteredTools.map((tool) => (
                  <div key={`${tool.server}-${tool.name}`} className="list-item">
                    <div className="list-item-main">
                      <div className="list-item-title-row">
                        <strong>{tool.name}</strong>
                        <span className="tag-badge">{tool.server}</span>
                      </div>
                      <span className="muted-text">{tool.description}</span>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
