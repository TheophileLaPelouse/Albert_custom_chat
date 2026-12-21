use std::fs;
use std::path::PathBuf;

/// A user-defined context: a name (used as the file name) and its content.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Context {
    pub name: String,
    pub content: String,
}

/// Errors from the context store.
#[derive(Debug)]
pub enum ContextError {
    NotFound(String),
    InvalidName(String),
    Io(std::io::Error),
}

impl std::fmt::Display for ContextError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ContextError::NotFound(name) => write!(f, "context '{name}' not found"),
            ContextError::InvalidName(name) => {
                write!(
                    f,
                    "invalid context name '{name}' (must be a safe file name)"
                )
            }
            ContextError::Io(e) => write!(f, "filesystem error: {e}"),
        }
    }
}

impl std::error::Error for ContextError {}

/// Store for user-defined contexts, persisted as markdown files in a directory.
#[derive(Debug, Clone)]
pub struct ContextStore {
    dir: PathBuf,
}

impl ContextStore {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        let dir = dir.into();
        fs::create_dir_all(&dir).expect("failed to create contexts directory");
        ContextStore { dir }
    }

    /// List all contexts (sorted by name).
    pub fn list(&self) -> Result<Vec<Context>, ContextError> {
        let mut contexts = Vec::new();
        for entry in fs::read_dir(&self.dir).map_err(ContextError::Io)? {
            let entry = entry.map_err(ContextError::Io)?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("md") {
                let name = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default()
                    .to_string();
                let content = fs::read_to_string(&path).map_err(ContextError::Io)?;
                contexts.push(Context { name, content });
            }
        }
        contexts.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(contexts)
    }

    /// Get a single context by name.
    pub fn get(&self, name: &str) -> Result<Context, ContextError> {
        let path = self.path_for(name)?;
        if !path.exists() {
            return Err(ContextError::NotFound(name.to_string()));
        }
        let content = fs::read_to_string(&path).map_err(ContextError::Io)?;
        Ok(Context {
            name: name.to_string(),
            content,
        })
    }

    /// Create or replace a context.
    pub fn save(&self, context: &Context) -> Result<(), ContextError> {
        let path = self.path_for(&context.name)?;
        fs::write(&path, &context.content).map_err(ContextError::Io)
    }

    /// Delete a context.
    pub fn delete(&self, name: &str) -> Result<(), ContextError> {
        let path = self.path_for(name)?;
        if !path.exists() {
            return Err(ContextError::NotFound(name.to_string()));
        }
        fs::remove_file(&path).map_err(ContextError::Io)
    }

    /// Build the file path for a context name, validating it is a safe file name.
    fn path_for(&self, name: &str) -> Result<PathBuf, ContextError> {
        if name.is_empty()
            || name.contains('/')
            || name.contains('\\')
            || name.contains("..")
            || name.chars().any(|c| c.is_control())
        {
            return Err(ContextError::InvalidName(name.to_string()));
        }
        Ok(self.dir.join(format!("{name}.md")))
    }
}

/// The default context used when none is selected.
pub const DEFAULT_CONTEXT: &str = "You are a helpful assistant. Answer concisely and accurately. If you are not sure about something, say so.";

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store() -> (ContextStore, tempfile::TempDir) {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = ContextStore::new(dir.path());
        (store, dir)
    }

    #[test]
    fn save_list_get_delete_roundtrip() {
        let (store, _dir) = temp_store();
        store
            .save(&Context {
                name: "my-context".into(),
                content: "You are a French expert.".into(),
            })
            .unwrap();

        let list = store.list().unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "my-context");
        assert_eq!(list[0].content, "You are a French expert.");

        let got = store.get("my-context").unwrap();
        assert_eq!(got.content, "You are a French expert.");

        store.delete("my-context").unwrap();
        assert!(store.list().unwrap().is_empty());
        assert!(matches!(
            store.get("my-context"),
            Err(ContextError::NotFound(_))
        ));
    }

    #[test]
    fn rejects_unsafe_names() {
        let (store, _dir) = temp_store();
        for bad in ["", "a/b", "..", "../evil", "a\\b", "a\nb"] {
            assert!(
                matches!(
                    store.save(&Context {
                        name: bad.into(),
                        content: "x".into()
                    }),
                    Err(ContextError::InvalidName(_))
                ),
                "name {bad:?} should be rejected"
            );
        }
    }
}
