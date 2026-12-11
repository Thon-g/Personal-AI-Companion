import { useEffect, useRef, useState, type ChangeEvent } from "react";
import { backendClient } from "../api/backendClient";
import type { KnowledgeDocument, KnowledgeSearchResult } from "../types/assistant";

export function KnowledgePanel() {
  const [documents, setDocuments] = useState<KnowledgeDocument[]>([]);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState<KnowledgeSearchResult[]>([]);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadDocuments = async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const docs = await backendClient.listKnowledge();
      setDocuments(docs);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Không tải được tài liệu");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadDocuments();
  }, []);

  const handleUpload = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;

    setUploading(true);
    setErrorMsg(null);
    try {
      await backendClient.uploadKnowledge(file);
      await loadDocuments();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Upload thất bại");
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (documentId: string) => {
    setErrorMsg(null);
    try {
      await backendClient.deleteKnowledge(documentId);
      setDocuments((prev) => prev.filter((doc) => doc.id !== documentId));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Xóa thất bại");
    }
  };

  const handleSearch = async () => {
    const clean = searchQuery.trim();
    if (!clean) return;
    setErrorMsg(null);
    try {
      const results = await backendClient.searchKnowledge(clean, 4);
      setSearchResults(results);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Tìm kiếm thất bại");
    }
  };

  return (
    <div className="panel-scroll">
      <div className="section-card">
        <div className="section-header">
          <span className="section-title">Nạp tài liệu RAG (PDF / TXT / MD)</span>
          <div className="stage-group">
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.txt,.md"
              hidden
              onChange={handleUpload}
            />
            <button
              type="button"
              className="btn primary"
              disabled={uploading}
              onClick={() => fileInputRef.current?.click()}
            >
              {uploading ? "Đang nạp..." : "Tải file lên"}
            </button>
            <button type="button" className="btn" onClick={() => void loadDocuments()}>
              Làm mới
            </button>
          </div>
        </div>
        {errorMsg && (
          <div style={{ color: "#fca5a5", fontSize: 12 }}>{errorMsg}</div>
        )}
      </div>

      <div className="section-card">
        <div className="section-header">
          <span className="section-title">Tìm thử trong Knowledge Base</span>
        </div>
        <div className="stage-group">
          <input
            className="input"
            style={{ flex: 1 }}
            placeholder="Nhập từ khóa hoặc câu hỏi kiểm tra RAG..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") void handleSearch();
            }}
          />
          <button type="button" className="btn" onClick={() => void handleSearch()}>
            Tìm kiếm
          </button>
        </div>

        {searchResults.length > 0 && (
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {searchResults.map((res, idx) => (
              <div key={`${res.chunk.document_id}-${res.chunk.chunk_index}-${idx}`} className="list-item">
                <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <strong>
                    {res.filename} (score: {res.score.toFixed(3)})
                  </strong>
                  <span className="muted-text">{res.chunk.content}</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="section-card">
        <div className="section-header">
          <span className="section-title">Tài liệu đã lưu ({documents.length})</span>
        </div>
        {loading ? (
          <div className="muted-text">Đang tải danh sách...</div>
        ) : documents.length === 0 ? (
          <div className="muted-text">Chưa có tài liệu nào trong cơ sở tri thức.</div>
        ) : (
          documents.map((doc) => (
            <div key={doc.id} className="list-item">
              <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                <strong>{doc.filename}</strong>
                <span className="muted-text">
                  {doc.chunk_count} chunks | {doc.content_type}
                </span>
              </div>
              <button
                type="button"
                className="btn danger"
                onClick={() => void handleDelete(doc.id)}
              >
                Xóa
              </button>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
