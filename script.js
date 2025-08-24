async function sendMessage() {
  const inputBox = document.getElementById("user-input");
  const message = inputBox.value;
  if (!message) return;

  const chatBox = document.getElementById("chat-box");
  chatBox.innerHTML += `<div class="user">You: ${message}</div>`;

  // Send to backend
  const response = await fetch("http://127.0.0.1:5000/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message })
  });

  const data = await response.json();
  chatBox.innerHTML += `<div class="bot">Bot: ${data.reply} (Sentiment: ${data.sentiment})</div>`;
  inputBox.value = "";
  chatBox.scrollTop = chatBox.scrollHeight;
}
