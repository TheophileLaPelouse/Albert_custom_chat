use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::albert::ChatMessage;

/// A checkpoint: a snapshot of a conversation at a point in time, used to
/// restore an earlier state (e.g. after stopping a generation, or to rewind
/// before a message).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Checkpoint {
    /// Stable id (e.g. "ck1", "ck2", ...).
    pub id: String,
    /// Human-readable label (e.g. "Before: <first words of the message>").
    pub label: String,
    /// Unix timestamp (seconds) when the checkpoint was taken.
    pub created_at: String,
    /// The conversation messages at the time of the checkpoint.
    pub messages: Vec<ChatMessage>,
    /// Partial assistant text captured at the time of the checkpoint (e.g.
    /// when the user stopped a generation). Empty when the checkpoint was
    /// taken before a message.
    #[serde(default)]
    pub partial: String,
    /// Index of the user message this checkpoint is attached to (the message
    /// the checkpoint lets you rewind *before*). `None` for checkpoints not
    /// tied to a specific message (e.g. "stopped" checkpoints).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message_index: Option<usize>,
}

/// A single tool execution: the arguments the model sent (e.g. the search
/// query) and the result that came back. Kept so the user can inspect what
/// happened during a conversation (debugging).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ToolExecution {
    /// Tool name (e.g. "search_web").
    pub name: String,
    /// The exact arguments the model sent, as a JSON string.
    pub arguments: String,
    /// Whether the execution succeeded.
    pub ok: bool,
    /// The full result text (search results, error message, ...).
    pub result: String,
    /// Unix timestamp (seconds) when the tool ran.
    pub created_at: String,
    /// Index (into the conversation's `messages`) of the assistant message
    /// this execution belongs to — the reply that was being generated when
    /// the tool ran. `None` when the reply was never persisted (e.g. empty).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assistant_index: Option<usize>,
}

/// A single conversation within a folder.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Conversation {
    pub id: String,
    pub created_at: String,
    pub messages: Vec<ChatMessage>,
    /// Checkpoints for this conversation, newest first.
    #[serde(default)]
    pub checkpoints: Vec<Checkpoint>,
    /// Tool executions that happened in this conversation, in order.
    #[serde(default)]
    pub tool_executions: Vec<ToolExecution>,
}

/// Rolling summary of a folder's conversations, produced by the cheap model.
///
/// `up_to_conversation` is the id of the last conversation whose content is
/// reflected in `text`; conversations after it still need to be summarized.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FolderSummary {
    pub text: String,
    pub up_to_conversation: Option<String>,
}

/// A folder: a named collection of conversations plus a rolling summary.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Folder {
    pub name: String,
    pub conversations: Vec<Conversation>,
    pub summary: FolderSummary,
    /// Monotonic counter used to generate unique conversation ids.
    #[serde(default)]
    next_id: u64,
}

impl Folder {
    /// Create an empty folder with the given name.
    pub fn new(name: impl Into<String>) -> Self {
        Folder {
            name: name.into(),
            conversations: Vec::new(),
            summary: FolderSummary {
                text: String::new(),
                up_to_conversation: None,
            },
            next_id: 0,
        }
    }

    /// Create a new conversation with a fresh id and the given initial messages.
    pub fn add_conversation(&mut self, messages: Vec<ChatMessage>) -> &Conversation {
        self.next_id += 1;
        let id = format!("c{}", self.next_id);
        let created_at = format!(
            "{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0)
        );
        self.conversations.push(Conversation {
            id,
            created_at,
            messages,
            checkpoints: Vec::new(),
            tool_executions: Vec::new(),
        });
        self.conversations.last().expect("just pushed")
    }

    /// Find a conversation by id.
    pub fn conversation(&self, id: &str) -> Option<&Conversation> {
        self.conversations.iter().find(|c| c.id == id)
    }

    /// Replace the messages of a conversation (used when the client re-sends
    /// the full history of an ongoing chat).
    pub fn set_conversation_messages(&mut self, id: &str, messages: Vec<ChatMessage>) -> bool {
        if let Some(c) = self.conversations.iter_mut().find(|c| c.id == id) {
            c.messages = messages;
            true
        } else {
            false
        }
    }

    /// Append a message to a conversation. Returns `false` when the
    /// conversation does not exist.
    pub fn append_message(&mut self, conversation_id: &str, message: ChatMessage) -> bool {
        if let Some(c) = self
            .conversations
            .iter_mut()
            .find(|c| c.id == conversation_id)
        {
            c.messages.push(message);
            true
        } else {
            false
        }
    }

    /// Record a tool execution in a conversation. Returns `false` when the
    /// conversation does not exist.
    pub fn add_tool_execution(
        &mut self,
        conversation_id: &str,
        execution: ToolExecution,
    ) -> bool {
        if let Some(c) = self.conversations.iter_mut().find(|c| c.id == conversation_id) {
            c.tool_executions.push(execution);
            true
        } else {
            false
        }
    }

    /// Add a checkpoint to a conversation (newest first). Returns `None`
    /// when the conversation does not exist.
    pub fn add_checkpoint(
        &mut self,
        conversation_id: &str,
        label: String,
        partial: String,
        message_index: Option<usize>,
    ) -> Option<Checkpoint> {
        let c = self.conversations.iter_mut().find(|c| c.id == conversation_id)?;
        let next = c
            .checkpoints
            .iter()
            .filter_map(|ck| ck.id.strip_prefix("ck").and_then(|s| s.parse::<u64>().ok()))
            .max()
            .unwrap_or(0)
            + 1;
        let checkpoint = Checkpoint {
            id: format!("ck{next}"),
            label,
            created_at: format!(
                "{}",
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0)
            ),
            messages: c.messages.clone(),
            partial,
            message_index,
        };
        c.checkpoints.insert(0, checkpoint.clone());
        Some(checkpoint)
    }

    /// Remove a checkpoint from a conversation. Returns `false` when the
    /// conversation or checkpoint does not exist.
    pub fn remove_checkpoint(&mut self, conversation_id: &str, checkpoint_id: &str) -> bool {
        if let Some(c) = self
            .conversations
            .iter_mut()
            .find(|c| c.id == conversation_id)
        {
            let before = c.checkpoints.len();
            c.checkpoints.retain(|ck| ck.id != checkpoint_id);
            c.checkpoints.len() != before
        } else {
            false
        }
    }

    /// Restore a conversation to a checkpoint: replace its messages with the
    /// checkpoint's snapshot. Returns `false` when the conversation or
    /// checkpoint does not exist.
    pub fn restore_checkpoint(
        &mut self,
        conversation_id: &str,
        checkpoint_id: &str,
    ) -> bool {
        if let Some(c) = self
            .conversations
            .iter_mut()
            .find(|c| c.id == conversation_id)
        {
            if let Some(ck) = c.checkpoints.iter().find(|ck| ck.id == checkpoint_id) {
                c.messages = ck.messages.clone();
                true
            } else {
                false
            }
        } else {
            false
        }
    }

    /// The conversations that come after `up_to` (exclusive), i.e. the ones
    /// that still need to be folded into the summary.
    pub fn conversations_after(&self, up_to: Option<&str>) -> &[Conversation] {
        match up_to {
            None => &self.conversations,
            Some(id) => {
                let idx = self
                    .conversations
                    .iter()
                    .position(|c| c.id == id)
                    .map(|i| i + 1)
                    .unwrap_or(0);
                &self.conversations[idx.min(self.conversations.len())..]
            }
        }
    }
}

/// Errors from the history store.
#[derive(Debug)]
pub enum HistoryError {
    NotFound(String),
    InvalidName(String),
    Io(std::io::Error),
}

impl std::fmt::Display for HistoryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HistoryError::NotFound(name) => write!(f, "folder '{name}' not found"),
            HistoryError::InvalidName(name) => {
                write!(f, "invalid folder name '{name}' (must be a safe file name)")
            }
            HistoryError::Io(e) => write!(f, "filesystem error: {e}"),
        }
    }
}

impl std::error::Error for HistoryError {}

/// Store for per-folder conversation histories, persisted as one JSON file per
/// folder in a directory. Mirrors the `ContextStore` file pattern.
#[derive(Debug, Clone)]
pub struct HistoryStore {
    dir: PathBuf,
    /// Serializes read-modify-write operations on folder files. Never held
    /// across an await point (all operations here are synchronous).
    lock: Arc<Mutex<()>>,
}

impl HistoryStore {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        let dir = dir.into();
        fs::create_dir_all(&dir).expect("failed to create history directory");
        HistoryStore {
            dir,
            lock: Arc::new(Mutex::new(())),
        }
    }

    /// Acquire the store lock, mapping a poisoned mutex to an IO error.
    fn lock_guard(&self) -> Result<std::sync::MutexGuard<'_, ()>, HistoryError> {
        self.lock
            .lock()
            .map_err(|e| HistoryError::Io(std::io::Error::other(e.to_string())))
    }

    /// List all folder names (sorted).
    pub fn list(&self) -> Result<Vec<String>, HistoryError> {
        let _guard = self.lock_guard()?;
        let mut names = Vec::new();
        for entry in fs::read_dir(&self.dir).map_err(HistoryError::Io)? {
            let entry = entry.map_err(HistoryError::Io)?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("json")
                && let Some(name) = path.file_stem().and_then(|s| s.to_str())
            {
                names.push(name.to_string());
            }
        }
        names.sort();
        Ok(names)
    }

    /// Get a folder by name.
    pub fn get(&self, name: &str) -> Result<Folder, HistoryError> {
        let _guard = self.lock_guard()?;
        self.get_unlocked(name)
    }

    /// Create a folder if it does not exist; returns the (possibly existing)
    /// folder. Idempotent.
    pub fn create(&self, name: &str) -> Result<Folder, HistoryError> {
        let _guard = self.lock_guard()?;
        let path = self.path_for(name)?;
        if path.exists() {
            return self.get_unlocked(name);
        }
        let folder = Folder::new(name);
        self.save_unlocked(&folder)?;
        Ok(folder)
    }

    /// Create or replace a folder.
    pub fn save(&self, folder: &Folder) -> Result<(), HistoryError> {
        let _guard = self.lock_guard()?;
        self.save_unlocked(folder)
    }

    /// Delete a folder.
    pub fn delete(&self, name: &str) -> Result<(), HistoryError> {
        let _guard = self.lock_guard()?;
        let path = self.path_for(name)?;
        if !path.exists() {
            return Err(HistoryError::NotFound(name.to_string()));
        }
        fs::remove_file(&path).map_err(HistoryError::Io)
    }

    /// Append a message to a conversation inside a folder, persisting the
    /// change. Returns `false` when the folder or conversation does not exist.
    pub fn append_message(
        &self,
        folder_name: &str,
        conversation_id: &str,
        message: ChatMessage,
    ) -> Result<bool, HistoryError> {
        let _guard = self.lock_guard()?;
        let mut folder = self.get_unlocked(folder_name)?;
        let ok = folder.append_message(conversation_id, message);
        if ok {
            self.save_unlocked(&folder)?;
        }
        Ok(ok)
    }

    /// Record a tool execution in a conversation, persisting the change.
    /// Returns `false` when the folder or conversation does not exist.
    pub fn add_tool_execution(
        &self,
        folder_name: &str,
        conversation_id: &str,
        execution: ToolExecution,
    ) -> Result<bool, HistoryError> {
        let _guard = self.lock_guard()?;
        let mut folder = self.get_unlocked(folder_name)?;
        let ok = folder.add_tool_execution(conversation_id, execution);
        if ok {
            self.save_unlocked(&folder)?;
        }
        Ok(ok)
    }

    /// Replace the messages of a conversation, persisting the change.
    pub fn set_conversation_messages(
        &self,
        folder_name: &str,
        conversation_id: &str,
        messages: Vec<ChatMessage>,
    ) -> Result<bool, HistoryError> {
        let _guard = self.lock_guard()?;
        let mut folder = self.get_unlocked(folder_name)?;
        let ok = folder.set_conversation_messages(conversation_id, messages);
        if ok {
            self.save_unlocked(&folder)?;
        }
        Ok(ok)
    }

    /// Store the summary of a folder, persisting the change.
    pub fn set_summary(
        &self,
        folder_name: &str,
        text: String,
        up_to_conversation: Option<String>,
    ) -> Result<(), HistoryError> {
        let _guard = self.lock_guard()?;
        let mut folder = self.get_unlocked(folder_name)?;
        folder.summary = FolderSummary {
            text,
            up_to_conversation,
        };
        self.save_unlocked(&folder)
    }

    /// Add a checkpoint to a conversation, persisting the change. Returns
    /// `None` when the conversation does not exist.
    pub fn add_checkpoint(
        &self,
        folder_name: &str,
        conversation_id: &str,
        label: String,
        partial: String,
        message_index: Option<usize>,
    ) -> Result<Option<Checkpoint>, HistoryError> {
        let _guard = self.lock_guard()?;
        let mut folder = self.get_unlocked(folder_name)?;
        let ck = folder.add_checkpoint(conversation_id, label, partial, message_index);
        if ck.is_some() {
            self.save_unlocked(&folder)?;
        }
        Ok(ck)
    }

    /// Remove a checkpoint from a conversation, persisting the change.
    pub fn remove_checkpoint(
        &self,
        folder_name: &str,
        conversation_id: &str,
        checkpoint_id: &str,
    ) -> Result<bool, HistoryError> {
        let _guard = self.lock_guard()?;
        let mut folder = self.get_unlocked(folder_name)?;
        let ok = folder.remove_checkpoint(conversation_id, checkpoint_id);
        if ok {
            self.save_unlocked(&folder)?;
        }
        Ok(ok)
    }

    /// Restore a conversation to a checkpoint, persisting the change.
    pub fn restore_checkpoint(
        &self,
        folder_name: &str,
        conversation_id: &str,
        checkpoint_id: &str,
    ) -> Result<bool, HistoryError> {
        let _guard = self.lock_guard()?;
        let mut folder = self.get_unlocked(folder_name)?;
        let ok = folder.restore_checkpoint(conversation_id, checkpoint_id);
        if ok {
            self.save_unlocked(&folder)?;
        }
        Ok(ok)
    }

    /// Delete a conversation from a folder, persisting the change. Returns
    /// `false` when the folder or conversation does not exist.
    pub fn delete_conversation(
        &self,
        folder_name: &str,
        conversation_id: &str,
    ) -> Result<bool, HistoryError> {
        let _guard = self.lock_guard()?;
        let mut folder = self.get_unlocked(folder_name)?;
        let before = folder.conversations.len();
        folder.conversations.retain(|c| c.id != conversation_id);
        if folder.conversations.len() == before {
            return Ok(false);
        }
        self.save_unlocked(&folder)?;
        Ok(true)
    }

    fn get_unlocked(&self, name: &str) -> Result<Folder, HistoryError> {
        let path = self.path_for(name)?;
        if !path.exists() {
            return Err(HistoryError::NotFound(name.to_string()));
        }
        let raw = fs::read_to_string(&path).map_err(HistoryError::Io)?;
        serde_json::from_str(&raw).map_err(|e| {
            HistoryError::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))
        })
    }

    fn save_unlocked(&self, folder: &Folder) -> Result<(), HistoryError> {
        let path = self.path_for(&folder.name)?;
        let raw = serde_json::to_string_pretty(folder).map_err(|e| {
            HistoryError::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))
        })?;
        fs::write(&path, raw).map_err(HistoryError::Io)
    }

    /// Build the file path for a folder name, validating it is a safe file name.
    fn path_for(&self, name: &str) -> Result<PathBuf, HistoryError> {
        if name.is_empty()
            || name.contains('/')
            || name.contains('\\')
            || name.contains("..")
            || name.chars().any(|c| c.is_control())
        {
            return Err(HistoryError::InvalidName(name.to_string()));
        }
        Ok(self.dir.join(format!("{name}.json")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store() -> (HistoryStore, tempfile::TempDir) {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = HistoryStore::new(dir.path());
        (store, dir)
    }

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: Some(content.to_string().into()),
            tool_calls: None,
            tool_call_id: None,
            reasoning: None,
        }
    }

    #[test]
    fn create_list_get_delete_roundtrip() {
        let (store, _dir) = temp_store();

        let folder = store.create("work").unwrap();
        assert!(folder.conversations.is_empty());
        assert!(store.list().unwrap() == vec!["work".to_string()]);

        let got = store.get("work").unwrap();
        assert_eq!(got.name, "work");

        store.delete("work").unwrap();
        assert!(store.list().unwrap().is_empty());
        assert!(matches!(
            store.get("work"),
            Err(HistoryError::NotFound(_))
        ));
    }

    #[test]
    fn create_is_idempotent() {
        let (store, _dir) = temp_store();
        store.create("a").unwrap();
        let again = store.create("a").unwrap();
        assert_eq!(again.name, "a");
        assert_eq!(store.list().unwrap().len(), 1);
    }

    #[test]
    fn rejects_unsafe_names() {
        let (store, _dir) = temp_store();
        for bad in ["", "a/b", "a\\b", "..", "../x", "a\nb"] {
            assert!(
                matches!(store.create(bad), Err(HistoryError::InvalidName(_))),
                "expected {bad:?} to be rejected"
            );
        }
    }

    #[test]
    fn add_conversation_and_append_message() {
        let (store, _dir) = temp_store();
        let mut folder = store.create("work").unwrap();

        let conv = folder.add_conversation(vec![msg("user", "hello")]);
        let conv_id = conv.id.clone();
        assert_eq!(folder.conversations.len(), 1);

        store.save(&folder).unwrap();
        assert!(store
            .append_message("work", &conv_id, msg("assistant", "hi"))
            .unwrap());

        let reloaded = store.get("work").unwrap();
        let conv = reloaded.conversation(&conv_id).unwrap();
        assert_eq!(conv.messages.len(), 2);
        assert_eq!(conv.messages[1].content_text(), "hi");
    }

    #[test]
    fn append_message_missing_conversation_returns_false() {
        let (store, _dir) = temp_store();
        store.create("work").unwrap();
        assert!(!store
            .append_message("work", "nope", msg("user", "x"))
            .unwrap());
    }

    #[test]
    fn conversations_after_pointer() {
        let mut folder = Folder::new("f");
        let c1 = folder.add_conversation(vec![msg("user", "one")]).id.clone();
        let c2 = folder.add_conversation(vec![msg("user", "two")]).id.clone();
        let c3 = folder.add_conversation(vec![msg("user", "three")]).id.clone();

        assert_eq!(folder.conversations_after(None).len(), 3);
        assert_eq!(folder.conversations_after(Some(&c1)).len(), 2);
        assert_eq!(folder.conversations_after(Some(&c2)).len(), 1);
        assert_eq!(folder.conversations_after(Some(&c3)).len(), 0);
        // Unknown pointer falls back to the whole list.
        assert_eq!(folder.conversations_after(Some("unknown")).len(), 3);
    }

    #[test]
    fn delete_conversation_roundtrip() {
        let (store, _dir) = temp_store();
        let mut folder = store.create("work").unwrap();
        let c1 = folder.add_conversation(vec![msg("user", "one")]).id.clone();
        let c2 = folder.add_conversation(vec![msg("user", "two")]).id.clone();
        store.save(&folder).unwrap();

        assert!(store.delete_conversation("work", &c1).unwrap());
        let reloaded = store.get("work").unwrap();
        assert_eq!(reloaded.conversations.len(), 1);
        assert_eq!(reloaded.conversations[0].id, c2);

        // Deleting again (or a missing conversation) returns false.
        assert!(!store.delete_conversation("work", &c1).unwrap());
        assert!(!store.delete_conversation("work", "nope").unwrap());
        // A missing folder is an error.
        assert!(matches!(
            store.delete_conversation("missing", &c1),
            Err(HistoryError::NotFound(_))
        ));
    }

    #[test]
    fn set_summary_persists() {
        let (store, _dir) = temp_store();
        let mut folder = store.create("work").unwrap();
        let conv = folder.add_conversation(vec![msg("user", "hello")]);
        let conv_id = conv.id.clone();
        store.save(&folder).unwrap();

        store
            .set_summary("work", "A summary".into(), Some(conv_id.clone()))
            .unwrap();

        let reloaded = store.get("work").unwrap();
        assert_eq!(reloaded.summary.text, "A summary");
        assert_eq!(reloaded.summary.up_to_conversation.as_deref(), Some(conv_id.as_str()));
    }

    #[test]
    fn checkpoint_add_restore_delete_roundtrip() {
        let (store, _dir) = temp_store();
        let mut folder = store.create("work").unwrap();
        let conv = folder.add_conversation(vec![msg("user", "hello")]);
        let conv_id = conv.id.clone();
        store.save(&folder).unwrap();

        // Add a checkpoint.
        let ck = store
            .add_checkpoint("work", &conv_id, "Before: hello".into(), String::new(), None)
            .unwrap()
            .expect("checkpoint created");
        assert_eq!(ck.id, "ck1");
        assert_eq!(ck.label, "Before: hello");
        assert_eq!(ck.messages.len(), 1);

        // Add a second checkpoint — ids are monotonic.
        let ck2 = store
            .add_checkpoint("work", &conv_id, "Before: second".into(), "partial".into(), None)
            .unwrap()
            .expect("checkpoint created");
        assert_eq!(ck2.id, "ck2");
        assert_eq!(ck2.partial, "partial");

        // Newest first.
        let reloaded = store.get("work").unwrap();
        let conv = reloaded.conversation(&conv_id).unwrap();
        assert_eq!(conv.checkpoints.len(), 2);
        assert_eq!(conv.checkpoints[0].id, "ck2");
        assert_eq!(conv.checkpoints[1].id, "ck1");

        // Restore to the first checkpoint.
        assert!(store
            .restore_checkpoint("work", &conv_id, "ck1")
            .unwrap());
        let reloaded = store.get("work").unwrap();
        let conv = reloaded.conversation(&conv_id).unwrap();
        assert_eq!(conv.messages.len(), 1);
        assert_eq!(conv.messages[0].content_text(), "hello");

        // Delete a checkpoint.
        assert!(store.remove_checkpoint("work", &conv_id, "ck2").unwrap());
        let reloaded = store.get("work").unwrap();
        let conv = reloaded.conversation(&conv_id).unwrap();
        assert_eq!(conv.checkpoints.len(), 1);
        assert_eq!(conv.checkpoints[0].id, "ck1");

        // Missing conversation / checkpoint → false.
        assert!(!store
            .add_checkpoint("work", "nope", "x".into(), String::new(), None)
            .unwrap()
            .is_some());
        assert!(!store.remove_checkpoint("work", &conv_id, "nope").unwrap());
        assert!(!store.restore_checkpoint("work", &conv_id, "nope").unwrap());
    }
}
