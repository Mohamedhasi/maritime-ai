import React, { useState, useEffect, useRef } from "react";
import axios from "axios";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import "./App.css";

// --- ICONS (SVG) ---
const PlusIcon = () => <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><line x1="12" y1="5" x2="12" y2="19"></line><line x1="5" y1="12" x2="19" y2="12"></line></svg>;
const ChatIcon = () => <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path></svg>;
const MenuIcon = () => <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><line x1="3" y1="12" x2="21" y2="12"></line><line x1="3" y1="6" x2="21" y2="6"></line><line x1="3" y1="18" x2="21" y2="18"></line></svg>;
const SendIcon = () => <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><line x1="22" y1="2" x2="11" y2="13"></line><polygon points="22 2 15 22 11 13 2 9 22 2"></polygon></svg>;
const UserIcon = () => <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#555" strokeWidth="2"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path><circle cx="12" cy="7" r="4"></circle></svg>;
const BotIcon = () => <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#64ffda" strokeWidth="2"><rect x="3" y="11" width="18" height="10" rx="2"></rect><circle cx="12" cy="5" r="2"></circle><path d="M12 7v4"></path><line x1="8" y1="16" x2="8" y2="16"></line><line x1="16" y1="16" x2="16" y2="16"></line></svg>;

function App() {
  const [input, setInput] = useState("");
  const [sessionId, setSessionId] = useState("");
  const [messages, setMessages] = useState([]);
  const [sessions, setSessions] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const [isSidebarOpen, setIsSidebarOpen] = useState(true);
  const [selectedImage, setSelectedImage] = useState(null);

  // Right-click context menu state
  const [contextMenu, setContextMenu] = useState({
    visible: false,
    x: 0,
    y: 0,
    sessionId: null
  });

  // HITL
  const [pendingQuery, setPendingQuery] = useState("");

  const messagesEndRef = useRef(null);
  const textareaRef = useRef(null);

  // Initial Load
  useEffect(() => {
    fetchSessions();
    createNewSession();
  }, []);

  // Auto-scroll
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  // Resize textarea
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = "inherit";
      const scrollHeight = textareaRef.current.scrollHeight;
      textareaRef.current.style.height = `${Math.min(scrollHeight, 200)}px`;
    }
  }, [input]);

  // Close context menu on click elsewhere
  useEffect(() => {
    const closeMenu = () => {
      if (contextMenu.visible) {
        setContextMenu({ visible: false, x: 0, y: 0, sessionId: null });
      }
    };
    window.addEventListener("click", closeMenu);
    return () => window.removeEventListener("click", closeMenu);
  }, [contextMenu]);

  // API Calls
  const fetchSessions = async () => {
    try {
      const res = await axios.get("http://localhost:8000/sessions");
      setSessions(res.data);
    } catch (e) {
      setSessions([{ session_id: "demo", title: "Current Inspection" }]);
    }
  };

  const createNewSession = () => {
    const newId = "sess-" + Math.random().toString(36).substr(2, 9);
    setSessionId(newId);
    setMessages([
      {
        sender: "bot",
        text: "Hello! I am your Maritime AI. I can draft emails, create checklists, and look up sire 2.0 manuals."
      }
    ]);
    setPendingQuery("");
  };

  const loadSession = async (id) => {
    setSessionId(id);
    setMessages([]);
    setSelectedImage(null);
    try {
      const res = await axios.get(`http://localhost:8000/history/${id}`);
      const history = res.data.map((msg) => ({
        sender: msg.sender,
        text: msg.text,
        actionRequired: msg.action_required || false,
        sources: msg.sources || [],
        images: msg.images || []
      }));
      setMessages(history);
    } catch (e) {
      console.error(e);
    }
  };

  // DELETE CHAT (right-click)
  const deleteChat = async (id) => {
    try {
      await axios.delete(`http://localhost:8000/sessions/${id}`);

      // Remove from sidebar UI
      setSessions((prev) => prev.filter((s) => s.session_id !== id));

      // If deleting current session → start new one
      if (sessionId === id) {
        createNewSession();
      }
    } catch (e) {
      console.error("Delete error:", e);
      alert("Failed to delete chat");
    }
  };

  // Send message
  const sendMessage = async (textOverride = null, isApproved = false) => {
    const textToSend = textOverride || input;
    if (!textToSend.trim()) return;

    if (!isApproved) {
      const userMsg = { sender: "user", text: textToSend };
      setMessages((prev) => [...prev, userMsg]);
      setInput("");
      if (textareaRef.current) textareaRef.current.style.height = "24px";
    }

    setIsLoading(true);

    try {
      const res = await axios.post("http://localhost:8000/chat", {
        query: textToSend,
        session_id: sessionId,
        approved: isApproved
      });

      const data = res.data;

      const botMsg = {
        sender: "bot",
        text: data.answer,
        actionRequired: data.action_required,
        sources: data.evidence || [],
        images: data.images || []
      };

      setMessages((prev) => [...prev, botMsg]);

      if (data.action_required) {
        setPendingQuery(textToSend);
      } else {
        setPendingQuery("");
      }
    } catch (e) {
      setMessages((prev) => [...prev, { sender: "bot", text: " Error connecting to Maritime Agent." }]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  const handleDecision = async (decision) => {
    setMessages((prev) => prev.map((m) => ({ ...m, actionRequired: false })));

    if (decision === "APPROVED") {
      sendMessage(pendingQuery, true);
    } else {
      setMessages((prev) => [...prev, { sender: "bot", text: " Action cancelled." }]);
      setPendingQuery("");
    }
  };

  return (
    <div className="app-container">
      
      {/* SIDEBAR */}
      <aside className={`sidebar ${isSidebarOpen ? "open" : "closed"}`}>
        <div className="sidebar-header">
          <button className="new-chat-btn" onClick={createNewSession}>
            <PlusIcon /> <span style={{ marginLeft: "8px" }}>New Chat</span>
          </button>
        </div>

        <div className="history-list">
          <div className="history-label">Recent Chats</div>

          {sessions.map((sess) => (
            <div
              key={sess.session_id}
              className={`history-item ${sessionId === sess.session_id ? "active" : ""}`}
              onContextMenu={(e) => {
                e.preventDefault();
                setContextMenu({
                  visible: true,
                  x: e.pageX,
                  y: e.pageY,
                  sessionId: sess.session_id
                });
              }}
            >
              <div onClick={() => loadSession(sess.session_id)} style={{ flex: 1, display: "flex", alignItems: "center" }}>
                <ChatIcon />
                <span className="history-title">{sess.title || "New Session"}</span>
              </div>
            </div>
          ))}
        </div>
      </aside>

      {/* MAIN CHAT */}
      <section className="main-chat">
        <header className="top-nav">
          <button onClick={() => setIsSidebarOpen(!isSidebarOpen)} className="toggle-btn">
            <MenuIcon />
          </button>
          <div className="model-selector">
            MARITIME <span style={{ color: "#64ffda", marginLeft: "5px" }}>AI</span>
          </div>
        </header>

        {/* MESSAGES */}
        <div className="messages-scroll">
          {messages.map((msg, i) => (
            <div key={i} className={`message-row ${msg.sender}`}>
              <div className="avatar-col">
                {msg.sender === "user" ? (
                  <div className="avatar user"><UserIcon /></div>
                ) : (
                  <div className="avatar bot"><BotIcon /></div>
                )}
              </div>

              <div className="message-content">
                <div className="sender-name">{msg.sender === "user" ? "You" : "Assistant"}</div>

                <div className="markdown-body">
                  <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.text}</ReactMarkdown>
                </div>

                {msg.images?.length > 0 && (
                  <div className="image-grid">
                    {msg.images.map((img, idx) => (
                      <div key={idx} className="img-thumbnail" onClick={() => setSelectedImage(img)}>
                        <img src={img.data} alt="Context" />
                      </div>
                    ))}
                  </div>
                )}

                {msg.actionRequired && (
                  <div className="approval-box">
                    <div className="approval-title"> Approval Required</div>
                    <div style={{ marginBottom: "10px", fontSize: "0.9rem" }}>The agent has prepared an action. Do you want to proceed?</div>
                    <div className="approval-buttons">
                      <button onClick={() => handleDecision("APPROVED")} className="btn-approve">
                        Approve{" "}
                      </button>
                      <button onClick={() => handleDecision("REJECTED")} className="btn-reject">
                        Reject
                      </button>
                    </div>
                  </div>
                )}

                {msg.sources && msg.sources.length > 0 && (
                  <div style={{ marginTop: "12px", borderTop: "1px solid #233554", paddingTop: "8px", fontSize: "0.75rem", color: "#8892b0" }}>
                    <strong>References:</strong>
                    <ul style={{ paddingLeft: "20px", margin: "5px 0" }}>
                      {msg.sources.map((src, idx) => (
                        <li key={idx}>{src.source || "Document"} (p.{src.page})</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </div>
          ))}

          {isLoading && (
            <div className="message-row bot">
              <div className="avatar-col"><div className="avatar bot"><BotIcon /></div></div>
              <div className="message-content loading-pulse">Thinking...</div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        {/* INPUT */}
        <div className="input-container">
          <div className="input-box-wrapper">
            <textarea
              ref={textareaRef}
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={
                pendingQuery ? "Please approve or reject the action above..." : "Message Maritime AI..."
              }
              disabled={isLoading || pendingQuery !== ""}
            />
            <button
              className={`send-btn ${input.trim() ? "active" : ""}`}
              onClick={() => sendMessage()}
              disabled={isLoading || !input.trim() || pendingQuery !== ""}
            >
              <SendIcon />
            </button>
          </div>
        </div>
      </section>

      {/* IMAGE MODAL */}
      {selectedImage && (
        <div className="modal-backdrop" onClick={() => setSelectedImage(null)}>
          <div className="modal-content" onClick={(e) => e.stopPropagation()}>
            <button className="modal-close" onClick={() => setSelectedImage(null)}>×</button>
            <img src={selectedImage.data} alt="Full" />
            <p className="modal-caption">{selectedImage.caption}</p>
          </div>
        </div>
      )}

      {/* CONTEXT MENU (Right-click delete) */}
      {contextMenu.visible && (
        <div
          className="context-menu"
          style={{
            top: contextMenu.y,
            left: contextMenu.x
          }}
          onClick={() => {
            deleteChat(contextMenu.sessionId);
            setContextMenu({ visible: false, x: 0, y: 0, sessionId: null });
          }}
        >
          Delete Chat
        </div>
      )}
    </div>
  );
}

export default App;
