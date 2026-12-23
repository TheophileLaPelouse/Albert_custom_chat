mod agents;
mod albert;
mod config;
mod context;
mod files;
mod history;
mod prompt;
mod routes;
mod search;
mod tools;

use std::sync::Arc;

use agents::AgentState;
use config::Config;
use context::ContextStore;
use files::FileStore;
use history::HistoryStore;
use routes::{AppState, router};
use search::SearchClient;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() {
    dotenvy::dotenv().ok();
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,tower_http=info")),
        )
        .init();

    let config = Config::from_env();
    let albert = albert::AlbertClient::new(&config);
    let agents = AgentState::new(Arc::new(config.clone()), albert.clone());

    // Warm the model pool so the first chat request doesn't have to wait.
    match albert.list_models().await {
        Ok(models) => {
            agents.refresh_models(models.clone()).await;
            // Probe vision capabilities in the background so the UI can show
            // which models accept images. Static defaults are used until the
            // probe completes.
            let probe_agents = agents.clone();
            let probe_albert = albert.clone();
            tokio::spawn(async move {
                for m in models {
                    // Audio models (whisper) are known: they transcribe audio.
                    if m.model_type.as_deref() == Some("automatic-speech-recognition") {
                        probe_agents
                            .set_capabilities(
                                &m.id,
                                crate::albert::ModelCapabilities {
                                    vision: false,
                                    audio: true,
                                    tools: false,
                                },
                            )
                            .await;
                        tracing::info!("audio model: {} -> audio", m.id);
                        continue;
                    }
                    if m.model_type.as_deref() != Some("text-generation") {
                        continue;
                    }
                    let vision = probe_albert.probe_vision(&m.id).await;
                    let tools = probe_albert.probe_tools(&m.id).await;
                    probe_agents
                        .set_capabilities(
                            &m.id,
                            crate::albert::ModelCapabilities {
                                vision,
                                audio: false,
                                tools,
                            },
                        )
                        .await;
                    tracing::info!(
                        "capability probe: {} -> vision: {}, tools: {}",
                        m.id,
                        vision,
                        tools
                    );
                }
            });
        }
        Err(e) => tracing::warn!("failed to load models at startup: {e}"),
    }

    let state = AppState {
        config: Arc::new(config.clone()),
        albert,
        agents,
        search: SearchClient::new(),
        contexts: ContextStore::new("contexts"),
        history: HistoryStore::new("history"),
        files: FileStore::new("uploads"),
    };

    let app = router(state);
    let addr = format!("0.0.0.0:{}", config.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .unwrap_or_else(|e| panic!("failed to bind {addr}: {e}"));
    tracing::info!("app_ia listening on http://{addr}");
    axum::serve(listener, app).await.expect("server error");
}
