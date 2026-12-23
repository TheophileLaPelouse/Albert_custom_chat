use std::fs;
use std::path::PathBuf;

use uuid::Uuid;

/// A stored file: metadata plus the on-disk location.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StoredFile {
    /// Unique id (also the file name on disk, without extension).
    pub id: String,
    /// Original file name as uploaded by the user.
    pub filename: String,
    /// MIME type (e.g. `image/png`).
    pub mime: String,
    /// Size in bytes.
    pub size: u64,
}

/// Errors from the file store.
#[derive(Debug)]
pub enum FileError {
    NotFound(String),
    Io(std::io::Error),
}

impl std::fmt::Display for FileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FileError::NotFound(id) => write!(f, "file '{id}' not found"),
            FileError::Io(e) => write!(f, "filesystem error: {e}"),
        }
    }
}

impl std::error::Error for FileError {}

/// Store for uploaded files, persisted as raw bytes in a directory.
///
/// Each file is stored under its id (a UUID) with no extension; the metadata
/// (original filename, MIME type, size) is persisted in a sidecar
/// `{id}.json` so it survives restarts.
#[derive(Debug, Clone)]
pub struct FileStore {
    dir: PathBuf,
}

impl FileStore {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        let dir = dir.into();
        fs::create_dir_all(&dir).expect("failed to create uploads directory");
        FileStore { dir }
    }

    /// The on-disk path for a stored file's bytes.
    fn path_for(&self, id: &str) -> PathBuf {
        self.dir.join(id)
    }

    /// The on-disk path for a stored file's metadata sidecar.
    fn meta_path_for(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    /// Store raw bytes and return the file metadata.
    pub fn save(&self, bytes: Vec<u8>, filename: &str, mime: &str) -> Result<StoredFile, FileError> {
        let id = Uuid::new_v4().simple().to_string();
        let meta = StoredFile {
            id: id.clone(),
            filename: filename.to_string(),
            mime: mime.to_string(),
            size: bytes.len() as u64,
        };
        fs::write(self.path_for(&id), &bytes).map_err(FileError::Io)?;
        let meta_json = serde_json::to_vec(&meta).map_err(|e| {
            FileError::Io(std::io::Error::other(e.to_string()))
        })?;
        fs::write(self.meta_path_for(&id), meta_json).map_err(FileError::Io)?;
        Ok(meta)
    }

    /// Read the raw bytes of a stored file.
    pub fn read(&self, id: &str) -> Result<Vec<u8>, FileError> {
        let path = self.path_for(id);
        if !path.exists() {
            return Err(FileError::NotFound(id.to_string()));
        }
        fs::read(&path).map_err(FileError::Io)
    }

    /// Read the metadata of a stored file (without the bytes).
    pub fn get(&self, id: &str) -> Result<StoredFile, FileError> {
        let path = self.meta_path_for(id);
        if !path.exists() {
            return Err(FileError::NotFound(id.to_string()));
        }
        let meta: StoredFile = serde_json::from_slice(&fs::read(&path).map_err(FileError::Io)?)
            .map_err(|e| FileError::Io(std::io::Error::other(e.to_string())))?;
        Ok(meta)
    }

    /// Delete a stored file (bytes + metadata). Missing files are ignored.
    pub fn delete(&self, id: &str) -> Result<(), FileError> {
        for path in [self.path_for(id), self.meta_path_for(id)] {
            if path.exists() {
                fs::remove_file(&path).map_err(FileError::Io)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_read_get_delete_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileStore::new(dir.path());
        let f = store.save(b"hello".to_vec(), "a.txt", "text/plain").unwrap();
        assert_eq!(store.read(&f.id).unwrap(), b"hello");
        assert_eq!(f.size, 5);
        // Metadata survives (persisted in the sidecar).
        let meta = store.get(&f.id).unwrap();
        assert_eq!(meta.filename, "a.txt");
        assert_eq!(meta.mime, "text/plain");
        assert_eq!(meta.size, 5);
        store.delete(&f.id).unwrap();
        assert!(matches!(store.read(&f.id), Err(FileError::NotFound(_))));
        assert!(matches!(store.get(&f.id), Err(FileError::NotFound(_))));
    }

    #[test]
    fn delete_missing_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileStore::new(dir.path());
        store.delete("nope").unwrap();
    }
}
