# Guide : créer un nouveau tool et le donner au modèle

Ce guide explique comment ajouter un nouvel outil (tool) que le modèle peut
appeler, en suivant l'architecture existante. Il répond aussi à la question
« comment le modèle sait-il qu'il peut appeler un outil ? ».

---

## 1. Comment le modèle est informé des outils disponibles

Le modèle ne « découvre » pas les outils tout seul : on les lui **déclare**
dans chaque requête, via le champ `tools` du `ChatRequest` (format OpenAI
function calling).

### Le flux complet

1. **`src/routes.rs`** — dans le handler `chat()`, la requête est construite
   avec la liste des outils sélectionnés par l'utilisateur (`body.tools`) :

   ```rust
   // `None` = tous les tools, `Some([])` = aucun, `Some(names)` = seulement ceux-là.
   let tools = state.agents.tools.declarations_for(body.tools.as_deref());
   let tools = if tools.is_empty() { None } else { Some(tools) };
   let request = ChatRequest {
       model: body.model.clone(),
       messages,
       temperature: body.temperature,
       max_tokens: body.max_tokens,
       stream: true,
       tools,
   };
   ```

   L'utilisateur choisit les tools activés via le menu 🧰 de l'interface
   (chargé depuis `GET /api/tools`). Le champ `tools` du body est envoyé par
   le frontend : `null` (tous), `[]` (aucun) ou une liste de noms.

2. **`src/tools.rs`** — `ToolRegistry::declarations()` transforme chaque
   `RegisteredTool` en déclaration OpenAI :

   ```rust
   pub fn declarations(&self) -> Vec<Tool> {
       self.tools.iter().map(|t| Tool {
           tool_type: "function".to_string(),
           function: ToolFunction {
               name: t.name.to_string(),
               description: t.description.to_string(),
               parameters: t.parameters.clone(),
           },
       }).collect()
   }
   ```

   Ce qui est envoyé au modèle ressemble à :

   ```json
   {
     "type": "function",
     "function": {
       "name": "describe_image",
       "description": "Décrit une image en utilisant un modèle vision dédié (gemma). ...",
       "parameters": {
         "type": "object",
         "properties": {
           "file_id": { "type": "string", "description": "..." },
           "question": { "type": "string", "description": "..." }
         },
         "required": ["file_id"]
       }
     }
   }
   ```

3. **Le modèle décide** — à partir de ces déclarations (nom + description +
   schéma des paramètres), le modèle choisit s'il appelle un outil, lequel,
   et avec quels arguments. Il répond alors avec `tool_calls` au lieu de
   texte.

4. **`src/agents.rs`** — `run_agent_loop` exécute les `tool_calls` :
   - il pousse le message assistant avec `tool_calls` dans l'historique,
   - il exécute le handler via `state.tools.execute(...)`,
   - il renvoie le résultat au modèle comme message `role: "tool"` avec
     `tool_call_id`,
   - il boucle (max `MAX_TOOL_ITERATIONS` itérations, défaut 20) jusqu'à ce
     que le modèle réponde en texte. La limite peut être surchargée par
     message via le champ `max_tool_iterations` du body `/api/chat` (clampé
     à 1..=100) ; l'UI l'expose dans le menu 🧰 (« Max tool rounds »).

   **Gestion des erreurs** : quand un tool échoue, le message renvoyé au
   modèle est enveloppé dans un texte explicite (« ERREUR du tool ...
   (récupérable) ») qui invite le modèle à réessayer avec des arguments
   corrigés, à utiliser un autre tool, ou à répondre directement — au lieu de
   traiter l'échec comme la fin de la tâche. Le prompt système (`src/prompt.rs`)
   renforce cette consigne.

### Le rôle du prompt système

En plus des déclarations, le prompt système (`src/prompt.rs`) guide le modèle
sur les fichiers attachés :

```
If the user attached a file, it is referenced in the message as
"[Fichier: <nom> (<type>, id: <id>)]". To read the file's content, call the
appropriate tool with its id (e.g. describe_image for an image). Do not claim
you saw the file's content without calling a tool.
```

> **Règle d'or** : la **description** du tool est ce que le modèle lit pour
> décider. Une description vague ou incomplète = le modèle n'appelle pas le
> tool. C'est le levier principal pour que le modèle utilise votre outil.

---

## 2. Anatomie d'un tool (`src/tools.rs`)

Chaque tool est un `RegisteredTool` :

```rust
pub struct RegisteredTool {
    pub name: &'static str,          // identifiant unique (snake_case)
    pub description: &'static str,   // ce que le modèle lit pour décider
    pub parameters: serde_json::Value, // JSON Schema des arguments
    pub handler: for<'a> fn(
        ToolContext<'a>,
        serde_json::Value,
    ) -> BoxFuture<'a, Result<String, String>>,
}
```

Le `ToolContext` donne accès aux ressources partagées :

```rust
pub struct ToolContext<'a> {
    pub albert: &'a AlbertClient,  // pour appeler d'autres modèles (vision, etc.)
    pub config: &'a Config,        // clés API, modèles, réglages
    pub files: &'a FileStore,      // fichiers uploadés (lire par id)
    pub search: &'a SearchClient,  // recherche web + fetch de pages (search_web, fetch_url)
}
```

---

## 3. Étapes pour ajouter un nouveau tool

### Étape 1 — Écrire la fonction de déclaration

Dans `src/tools.rs`, ajoutez une fonction `fn mon_tool() -> RegisteredTool` :

```rust
/// `mon_tool` — explique ici ce que fait le tool et quand l'utiliser.
fn mon_tool() -> RegisteredTool {
    RegisteredTool {
        name: "mon_tool",
        description: "Description claire en français ou anglais : quand l'appeler, ce \
                      qu'il fait, ce qu'il renvoie. Mentionnez les cas \
                      d'usage (ex. 'Appelez ce tool quand l'utilisateur ...').",
        parameters: json!({
            "type": "object",
            "properties": {
                "arg1": {
                    "type": "string",
                    "description": "Description de l'argument pour le modèle"
                }
            },
            "required": ["arg1"]
        }),
        handler: mon_tool_handler,
    }
}
```

### Étape 2 — Écrire le handler

Le handler reçoit le contexte et les arguments (JSON déjà parsé), et renvoie
le texte qui sera renvoyé au modèle comme résultat du tool :

```rust
fn mon_tool_handler(
    ctx: ToolContext<'_>,
    args: serde_json::Value,
) -> BoxFuture<'_, Result<String, String>> {
    Box::pin(async move {
        // 1. Valider les arguments (renvoyer Err avec un message clair si
        //    un argument requis manque — le modèle pourra corriger et réessayer).
        let arg1 = args
            .get("arg1")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "missing 'arg1' argument".to_string())?;

        // 2. Faire le travail (lire un fichier, appeler une API, un modèle...).
        //    Exemple : lire un fichier uploadé.
        let bytes = ctx
            .files
            .read(&arg1)
            .map_err(|e| format!("mon_tool: cannot read file '{arg1}': {e}"))?;

        // 3. Renvoyer le résultat texte (ou Err pour signaler un échec).
        Ok(format!("Résultat de mon_tool : {} octets lus", bytes.len()))
    })
}
```

**Conventions importantes :**
- **Toujours valider les arguments** avant de toucher au réseau/aux fichiers.
  Un `Err("missing 'x' argument")` est renvoyé au modèle qui peut corriger.
- Le résultat est un **texte** (pas un objet) — c'est ce que le modèle lit
  pour formuler sa réponse finale.
- Si le handler appelle un autre modèle (comme `describe_image`), utilisez
  `ctx.albert.chat(...)` avec `ctx.config.<modele>` et `stream: false`.
- Les handlers sont **async** via `BoxFuture` — pas de `blocking_send` dans
  un contexte async (panic).

### Étape 3 — Enregistrer le tool dans le registre

Dans `ToolRegistry::new()` :

```rust
pub fn new() -> Self {
    ToolRegistry {
        tools: vec![
            describe_image_tool(),
            mon_tool(),          // ← votre nouveau tool
        ],
    }
}
```

C'est **tout** : `declarations()` et `execute()` sont génériques, le tool est
automatiquement déclaré au modèle et exécutable.

### Étape 4 — Ajouter un test

Ajoutez un test dans le module `#[cfg(test)]` de `src/tools.rs` :

```rust
#[test]
fn registry_has_mon_tool() {
    let reg = ToolRegistry::new();
    let tool = reg.get("mon_tool").expect("tool registered");
    assert_eq!(tool.name, "mon_tool");
    // La déclaration est sérialisable et bien formée.
    let api = reg.declarations();
    let v = serde_json::to_value(&api.iter().find(|t| t.function.name == "mon_tool").unwrap()).unwrap();
    assert_eq!(v["type"], "function");
    assert_eq!(v["function"]["name"], "mon_tool");
    assert!(v["function"]["parameters"]["required"][0] == "arg1");
}
```

Pour tester un handler qui valide les arguments sans toucher au réseau,
copiez le pattern de `describe_image_rejects_bad_args` (Config factice +
`FileStore` sur un `tempdir`).

### Étape 5 — Vérifier

```bash
cargo check
cargo test
cargo clippy --all-targets
```

---

## 4. Checklist rapide

- [ ] `name` unique en `snake_case`
- [ ] `description` détaillée en français (c'est ce que le modèle lit !)
- [ ] `parameters` : JSON Schema avec `required` et descriptions par argument
- [ ] handler : valide les arguments → fait le travail → renvoie `Ok(texte)` / `Err(message)`
- [ ] tool ajouté dans `ToolRegistry::new()`
- [ ] test ajouté
- [ ] `cargo check && cargo test && cargo clippy --all-targets` propres

---

## 5. Exemples d'extensions futures

- **`transcribe_audio(file_id)`** — réutilise `ctx.files.read(file_id)` +
  `ctx.albert.transcribe_audio(...)` (whisper-large-v3) pour retranscrire un
  fichier audio déjà stocké.

> **Déjà implémentés** : `describe_image(file_id, question?)` (vision),
> `read_text_file(file_id)` (OCR via `lightonocr-3-4b`, configurable par
> `OCR_MODEL`), `search_web(query, limit?)` (recherche DuckDuckGo via
> `SearchClient`) et `fetch_url(url)` (lecture du texte d'une page web, avec
> garde anti-SSRF et extraction HTML→texte). Ils suivent exactement le patron
> décrit dans ce guide.
