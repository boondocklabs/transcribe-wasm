//! Store one version of each bundled model. Local uploads never enter Cache Storage.
use super::{Model, el, label, window};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::{Blob, Cache, Response};

const STORE: &str = "transcribe-wasm-models-v1";
const VERSION: &str = "X-Model-SHA256";

pub struct Hosted {
    pub name: &'static str,
    path: &'static str,
    version: Option<(String, u64)>,
}

impl Hosted {
    pub fn new(model: &Model) -> Self {
        let (path, attr) = match model {
            Model::Q4K => ("./model.gguf", "data-q4"),
            Model::Q8 => ("./nano-q8_0.gguf", "data-q8"),
            Model::Local(_) => unreachable!(),
        };
        let version = el("loader").get_attribute(attr).and_then(|s| {
            let (hash, size) = s.split_once(':')?;
            Some((hash.to_owned(), size.parse().ok()?))
        });
        Self {
            name: model.name(),
            path,
            version,
        }
    }

    pub fn url(&self) -> String {
        match &self.version {
            Some((hash, _)) => format!("{}?v={hash}", self.path),
            None => self.path.to_owned(),
        }
    }

    pub fn valid_size(&self, blob: &Blob) -> bool {
        blob.size() > 0.
            && self
                .version
                .as_ref()
                .is_none_or(|(_, size)| blob.size() as u64 == *size)
    }

    pub async fn read(&self) -> Result<Blob, JsValue> {
        let (hash, _) = self.version.as_ref().ok_or(JsValue::UNDEFINED)?;
        let cache = open().await?;
        let response = JsFuture::from(cache.match_with_str(self.path))
            .await?
            .dyn_into::<Response>()?;
        if response.headers().get(VERSION)?.as_ref() != Some(hash) {
            return Err(JsValue::UNDEFINED);
        }
        let blob = JsFuture::from(response.blob()?).await?.dyn_into::<Blob>()?;
        if !self.valid_size(&blob) {
            return Err(JsValue::UNDEFINED);
        }
        Ok(blob)
    }

    pub async fn save(&self, blob: &Blob) -> Result<(), JsValue> {
        let (hash, _) = self.version.as_ref().ok_or(JsValue::UNDEFINED)?;
        let cache = open().await?;
        let response = Response::new_with_opt_blob(Some(blob))?;
        response.headers().set(VERSION, hash)?;
        JsFuture::from(cache.put_with_str(self.path, &response)).await?;
        Ok(())
    }
}

async fn open() -> Result<Cache, JsValue> {
    let storage = window().caches()?;
    if storage.is_undefined() {
        return Err(JsValue::UNDEFINED);
    }
    JsFuture::from(storage.open(STORE)).await?.dyn_into()
}

pub async fn clear() {
    let result = async {
        let cache = open().await?;
        for path in ["./model.gguf", "./nano-q8_0.gguf"] {
            JsFuture::from(cache.delete_with_str(path)).await?;
        }
        Ok::<_, JsValue>(())
    }
    .await;
    label(
        "cacheStatus",
        if result.is_ok() {
            "Model cache cleared"
        } else {
            "Storage unavailable"
        },
    );
}
