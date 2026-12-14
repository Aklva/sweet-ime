//! Neural model settings, model switching, deletion, and download progress.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use sweet_engine::paths;
use sweet_ui::eframe::egui::{self, Color32, Frame, RichText};
use sweet_ui::{
    card_frame, card_group, section_header, setting_divider, setting_row, setting_row_custom,
    title_with_chips, toggle,
};

use super::App;

const MAX_SWZ_HEADER_BYTES: u64 = 32 * 1024 * 1024;
const MAX_SWZ_FILE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_DOWNLOAD_LOG_LINES: usize = 500;
static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ModelKind {
    Xsmall,
    /// zenz v3.1 small, replaced by sweet-zenz v1.2 small. Listed only while
    /// installed.
    Small,
    /// sweet-zenz v1.2 small: zenz v3.1 small fine-tuned for Sweet IME.
    SweetSmall,
    /// sweet-zenz v1 small, the earlier fine-tune. Listed only while installed.
    SweetSmallV1,
}

impl ModelKind {
    const ALL: [Self; 4] = [
        Self::Xsmall,
        Self::SweetSmall,
        Self::Small,
        Self::SweetSmallV1,
    ];

    const fn repo(self) -> &'static str {
        match self {
            Self::Xsmall => "Miwa-Keita/zenz-v3.1-xsmall",
            Self::Small => "Miwa-Keita/zenz-v3.1-small",
            Self::SweetSmall => "haruuuuu-1256/sweet-zenz-v1.2-small-gguf",
            Self::SweetSmallV1 => "haruuuuu-1256/sweet-zenz-v1-small-gguf",
        }
    }

    /// The `.gguf` file to download instead of the safetensors model.
    const fn gguf_file(self) -> Option<&'static str> {
        match self {
            Self::Xsmall | Self::Small => None,
            Self::SweetSmall | Self::SweetSmallV1 => Some("ggml-model-Q8_0.gguf"),
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Xsmall => "zenz v3.1 xsmall",
            Self::Small => "zenz v3.1 small",
            Self::SweetSmall => "sweet-zenz v1.2 small",
            Self::SweetSmallV1 => "sweet-zenz v1 small",
        }
    }

    const fn stored_filename(self) -> &'static str {
        match self {
            Self::Xsmall => "zenz-xsmall.swz",
            Self::Small => "zenz-small.swz",
            Self::SweetSmall => "sweet-zenz-v1.2-small.swz",
            Self::SweetSmallV1 => "sweet-zenz-v1-small.swz",
        }
    }

    const fn summary(self) -> &'static str {
        match self {
            Self::Xsmall => "軽量・高速（約 100 MB・平均 約 3.4 ms）— ライブ変換におすすめ",
            Self::Small => {
                "sweet-zenz v1.2 small に置き換わったモデルです。このまま使うことも、削除することもできます。"
            }
            Self::SweetSmall => {
                "zenz v3.1 small を Sweet IME 向けに追加学習（約 380 MB・zenz v3.1 small と同程度の速さ）— 同音異義語、VRChat・技術用語、ネットの言葉に強い"
            }
            Self::SweetSmallV1 => {
                "以前のバージョンです。より精度の高い sweet-zenz v1.2 small をおすすめします。"
            }
        }
    }

    const fn recommended(self) -> bool {
        matches!(self, Self::Xsmall)
    }

    /// An older model that can be kept or removed but is no longer offered.
    const fn legacy(self) -> bool {
        matches!(self, Self::Small | Self::SweetSmallV1)
    }

    /// The model's name in `zenz-active.txt`.
    const fn marker_label(self) -> &'static str {
        match self {
            Self::Xsmall => "xsmall",
            Self::Small => "small",
            Self::SweetSmall => "sweet-small-v1.2",
            Self::SweetSmallV1 => "sweet-small-v1",
        }
    }

    fn url(self) -> String {
        format!("https://huggingface.co/{}", self.repo())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModelSlot {
    Active(u64),
    Downloaded(u64),
    NotInstalled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ModelInventory {
    xsmall: ModelSlot,
    small: ModelSlot,
    sweet_small: ModelSlot,
    sweet_small_v1: ModelSlot,
    custom_active: Option<u64>,
    legacy_active: bool,
}

impl ModelInventory {
    const EMPTY: Self = Self {
        xsmall: ModelSlot::NotInstalled,
        small: ModelSlot::NotInstalled,
        sweet_small: ModelSlot::NotInstalled,
        sweet_small_v1: ModelSlot::NotInstalled,
        custom_active: None,
        legacy_active: false,
    };

    fn slot(&self, kind: ModelKind) -> ModelSlot {
        match kind {
            ModelKind::Xsmall => self.xsmall,
            ModelKind::Small => self.small,
            ModelKind::SweetSmall => self.sweet_small,
            ModelKind::SweetSmallV1 => self.sweet_small_v1,
        }
    }

    fn slot_mut(&mut self, kind: ModelKind) -> &mut ModelSlot {
        match kind {
            ModelKind::Xsmall => &mut self.xsmall,
            ModelKind::Small => &mut self.small,
            ModelKind::SweetSmall => &mut self.sweet_small,
            ModelKind::SweetSmallV1 => &mut self.sweet_small_v1,
        }
    }

    fn has_active(&self) -> bool {
        ModelKind::ALL
            .into_iter()
            .any(|kind| matches!(self.slot(kind), ModelSlot::Active(_)))
            || self.custom_active.is_some()
            || self.legacy_active
    }
}

/// Identifies a packed `.swz` file by its size (xsmall is ~98 MB, small is ~380 MB).
/// sweet-zenz is the size of small, so only the marker identifies it.
fn classify_swz_size(bytes: u64) -> Option<ModelKind> {
    match bytes {
        80_000_000..=160_000_000 => Some(ModelKind::Xsmall),
        280_000_000..=480_000_000 => Some(ModelKind::Small),
        _ => None,
    }
}

fn file_size(path: &Path) -> Option<u64> {
    std::fs::metadata(path).ok().map(|m| m.len())
}

/// Records which model `zenz.swz` holds, so a custom model whose size falls
/// in a built-in range is never mistaken for that built-in.
const ACTIVE_MARKER: &str = "zenz-active.txt";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveModel {
    Builtin(ModelKind),
    Custom,
    /// sweet-zenz under the legacy label whose version is not known yet
    /// (see `migrate_legacy_sweet`).
    LegacySweet,
}

fn file_fingerprint(path: &Path) -> Option<(u64, String)> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    let mut buf = [0u8; 64 * 1024];
    let mut read_total = 0usize;
    let mut hasher = Sha256::new();
    while read_total < buf.len() {
        let n = f.read(&mut buf[read_total..]).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[read_total..read_total + n]);
        read_total += n;
    }
    let hex: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    Some((len, hex))
}

fn read_marker(data_dir: &Path, active_fp: &(u64, String)) -> Option<ActiveModel> {
    let text = std::fs::read_to_string(data_dir.join(ACTIVE_MARKER)).ok()?;
    let mut parts = text.split_whitespace();
    let label = parts.next()?;
    let kind = if label == "custom" {
        ActiveModel::Custom
    } else if label == LEGACY_SWEET_LABEL {
        ActiveModel::LegacySweet
    } else {
        ActiveModel::Builtin(
            ModelKind::ALL
                .into_iter()
                .find(|kind| kind.marker_label() == label)?,
        )
    };
    let size: u64 = parts.next()?.parse().ok()?;
    let hash = parts.next()?;
    if parts.next().is_some() || size != active_fp.0 || hash != active_fp.1 {
        return None;
    }
    Some(kind)
}

fn format_marker(model: ActiveModel, fp: &(u64, String)) -> String {
    let label = match model {
        ActiveModel::Builtin(kind) => kind.marker_label(),
        ActiveModel::Custom => "custom",
        ActiveModel::LegacySweet => LEGACY_SWEET_LABEL,
    };
    format!("{label} {} {}", fp.0, fp.1)
}

fn write_marker_raw(data_dir: &Path, content: Option<&str>) -> std::io::Result<()> {
    let path = data_dir.join(ACTIVE_MARKER);
    match content {
        None => match std::fs::remove_file(&path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        },
        Some(text) => {
            std::fs::create_dir_all(data_dir)?;
            sweet_engine::user_file::write(&path, text)
        }
    }
}

/// Returns the identity and size of `zenz.swz`, using the marker file only
/// when its recorded size and prefix hash match the current file, and falling
/// back to the file size otherwise (older installs or external replacements).
fn active_model(data_dir: &Path) -> Option<(ActiveModel, u64)> {
    let active = data_dir.join("zenz.swz");
    let fp = file_fingerprint(&active)?;
    let id = read_marker(data_dir, &fp).unwrap_or_else(|| {
        classify_swz_size(fp.0).map_or(ActiveModel::Custom, ActiveModel::Builtin)
    });
    Some((id, fp.0))
}

/// Before v1.2 had its own names, both sweet-zenz versions were stored as
/// this file and recorded with this marker label.
const LEGACY_SWEET_FILE: &str = "sweet-zenz-small.swz";
const LEGACY_SWEET_LABEL: &str = "sweet-small";
/// SHA-256 of sweet-zenz v1.2 small packed from its pinned `.gguf`. Packing
/// is deterministic, and v1 shares v1.2's size and header, so only the whole
/// file tells them apart.
const SWEET_V12_SHA256: &str = "ad62fa265d0b08911e6bedc20c484ab6ae0f9ae6e1d887a0fd4d5b388be83a90";

/// Whether `path` holds sweet-zenz v1.2, or `None` if it could not be read.
fn is_sweet_v12(path: &Path) -> Option<bool> {
    sweet_engine::trust::sha256_file(path)
        .ok()
        .map(|hex| hex == SWEET_V12_SHA256)
}

fn has_legacy_sweet(data_dir: &Path) -> bool {
    if data_dir.join(LEGACY_SWEET_FILE).exists() {
        return true;
    }
    std::fs::read_to_string(data_dir.join(ACTIVE_MARKER))
        .ok()
        .and_then(|t| {
            t.strip_prefix(LEGACY_SWEET_LABEL)
                .map(|r| r.starts_with(' '))
        })
        .unwrap_or(false)
}

#[derive(Default)]
struct MigrationState {
    started: AtomicBool,
    finished: AtomicBool,
}

#[derive(Clone)]
struct InventoryCache {
    dir: PathBuf,
    inv: ModelInventory,
    at: Instant,
    migration: Arc<MigrationState>,
}

const INVENTORY_CACHE_KEY: &str = "sweet_neural_inventory_cache";

fn invalidate_inventory_cache(ctx: &egui::Context) {
    let key = egui::Id::unique(INVENTORY_CACHE_KEY);
    if let Some(mut cache) = ctx.data(|d| d.get_temp::<InventoryCache>(key)) {
        cache.at = Instant::now() - Duration::from_secs(60);
        ctx.data_mut(|d| d.insert_temp(key, cache));
    }
}

fn cached_models(ctx: &egui::Context, data_dir: Option<&Path>) -> ModelInventory {
    let Some(dir) = data_dir else {
        return ModelInventory::EMPTY;
    };
    let key = egui::Id::unique(INVENTORY_CACHE_KEY);
    let existing = ctx.data(|d| d.get_temp::<InventoryCache>(key));
    let mut cache = match existing {
        Some(c) if c.dir == dir => c,
        _ => InventoryCache {
            dir: dir.to_path_buf(),
            inv: inspect_models(dir),
            at: Instant::now(),
            migration: Arc::new(MigrationState::default()),
        },
    };
    let migration_done = cache.migration.finished.swap(false, Ordering::AcqRel);
    if migration_done || cache.at.elapsed() >= Duration::from_secs(2) {
        cache.inv = inspect_models(dir);
        cache.at = Instant::now();
    }
    if has_legacy_sweet(dir) && !cache.migration.started.swap(true, Ordering::AcqRel) {
        let dir = dir.to_path_buf();
        let state = Arc::clone(&cache.migration);
        let ctx2 = ctx.clone();
        std::thread::spawn(move || {
            migrate_legacy_sweet(&dir, is_sweet_v12);
            state.finished.store(true, Ordering::Release);
            ctx2.request_repaint();
        });
    }
    let inv = cache.inv;
    ctx.data_mut(|d| d.insert_temp(key, cache));
    inv
}

/// A file that cannot be read keeps its legacy name or label, so it is
/// classified on a later run rather than taken for v1.
fn migrate_legacy_sweet(data_dir: &Path, is_v12: impl Fn(&Path) -> Option<bool>) {
    let version = |path: &Path| {
        Some(if is_v12(path)? {
            ModelKind::SweetSmall
        } else {
            ModelKind::SweetSmallV1
        })
    };
    let stored = data_dir.join(LEGACY_SWEET_FILE);
    if stored.exists()
        && let Some(kind) = version(&stored)
    {
        let target = data_dir.join(kind.stored_filename());
        if !target.exists() {
            let _ = std::fs::rename(&stored, &target);
        }
    }
    let Ok(text) = std::fs::read_to_string(data_dir.join(ACTIVE_MARKER)) else {
        return;
    };
    if let Some(rest) = text.strip_prefix(LEGACY_SWEET_LABEL)
        && rest.starts_with(' ')
    {
        let active = data_dir.join("zenz.swz");
        if let Some(fp) = file_fingerprint(&active)
            && rest.split_whitespace().eq([fp.0.to_string(), fp.1.clone()])
            && let Some(kind) = version(&active)
        {
            let marker = format_marker(ActiveModel::Builtin(kind), &fp);
            let _ = write_marker_raw(data_dir, Some(&marker));
        }
    }
}

fn inspect_models(data_dir: &Path) -> ModelInventory {
    let mut inv = ModelInventory::EMPTY;
    match active_model(data_dir) {
        Some((ActiveModel::Builtin(kind), sz)) => *inv.slot_mut(kind) = ModelSlot::Active(sz),
        Some((ActiveModel::Custom, sz)) => inv.custom_active = Some(sz),
        Some((ActiveModel::LegacySweet, _)) => inv.legacy_active = true,
        None => {}
    }
    for kind in ModelKind::ALL {
        if inv.slot(kind) == ModelSlot::NotInstalled
            && let Some(sz) = file_size(&data_dir.join(kind.stored_filename()))
        {
            *inv.slot_mut(kind) = ModelSlot::Downloaded(sz);
        }
    }
    inv
}

fn unique_temp_path(path: &Path, tag: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut name = path.as_os_str().to_os_string();
    name.push(format!(".{}.{seq}.{tag}", std::process::id()));
    PathBuf::from(name)
}

/// Removes a `.swz` file safely even if another process has it memory-mapped
/// on Windows (renaming an open file on the same volume succeeds).
fn safe_remove(path: &Path) -> std::io::Result<()> {
    if !path.exists() {
        return Ok(());
    }
    let old = unique_temp_path(path, "old");
    std::fs::rename(path, &old)?;
    let _ = std::fs::remove_file(&old);
    Ok(())
}

/// Moves the current `zenz.swz` aside before activating another model: a
/// built-in model other than `keep` goes to its named file (kept), anything
/// else goes to a temporary backup (removed after success).
fn move_active_aside(
    data_dir: &Path,
    keep: Option<ModelKind>,
) -> Result<Option<(PathBuf, bool)>, String> {
    let active = data_dir.join("zenz.swz");
    let Some((id, _)) = active_model(data_dir) else {
        return Ok(None);
    };
    let fail = |e: std::io::Error| format!("既存モデルの退避に失敗しました: {e}");
    match id {
        ActiveModel::Builtin(old) if Some(old) != keep => {
            let archive = data_dir.join(old.stored_filename());
            safe_remove(&archive).map_err(fail)?;
            std::fs::rename(&active, &archive).map_err(fail)?;
            Ok(Some((archive, false)))
        }
        // Keep the legacy name, so a later run can still tell its version.
        ActiveModel::LegacySweet => {
            let archive = data_dir.join(LEGACY_SWEET_FILE);
            if archive.exists() {
                return Err("旧モデルの退避先が使用中です。設定を開き直してください。".into());
            }
            std::fs::rename(&active, &archive).map_err(fail)?;
            Ok(Some((archive, false)))
        }
        _ => {
            let temp = unique_temp_path(&active, "bak");
            std::fs::rename(&active, &temp).map_err(fail)?;
            Ok(Some((temp, true)))
        }
    }
}

/// Puts the previous model back after a failed activation and describes
/// where it remains if that also fails.
fn restore_backup(backup: Option<(PathBuf, bool)>, active: &Path, error: String) -> String {
    if let Some((path, _)) = backup
        && let Err(e) = std::fs::rename(&path, active)
    {
        return format!(
            "{error}（以前のモデルを元に戻せませんでした: {e}。以前のモデルは {} に残っています）",
            path.display()
        );
    }
    error
}

/// Renames `source` to `zenz.swz` with the previous model moved aside,
/// recording `id` bound to `source`'s fingerprint before the final rename so
/// `zenz.swz` and `zenz-active.txt` stay consistent on failure or crash.
fn swap_in(
    data_dir: &Path,
    source: &Path,
    keep: Option<ModelKind>,
    id: ActiveModel,
    apply_error: &str,
) -> Result<(), String> {
    let active = data_dir.join("zenz.swz");
    let new_fp =
        file_fingerprint(source).ok_or_else(|| format!("{apply_error}: ファイルを読めません"))?;
    let old_marker = std::fs::read_to_string(data_dir.join(ACTIVE_MARKER)).ok();
    let backup = move_active_aside(data_dir, keep)?;
    let new_marker = format_marker(id, &new_fp);
    if let Err(e) = write_marker_raw(data_dir, Some(&new_marker)) {
        let _ = write_marker_raw(data_dir, old_marker.as_deref());
        return Err(restore_backup(
            backup,
            &active,
            format!("モデル状態の保存に失敗しました: {e}"),
        ));
    }
    if let Err(e) = std::fs::rename(source, &active) {
        let _ = write_marker_raw(data_dir, old_marker.as_deref());
        return Err(restore_backup(
            backup,
            &active,
            format!("{apply_error}: {e}"),
        ));
    }
    // v2.0.0: the active model needs a sidecar for release builds.
    if let Err(e) = sweet_engine::trust::write_sidecar(&active) {
        let _ = std::fs::rename(&active, source);
        let _ = write_marker_raw(data_dir, old_marker.as_deref());
        return Err(restore_backup(
            backup,
            &active,
            format!("モデルの整合性ハッシュを保存できませんでした: {e}"),
        ));
    }
    if let Some((temp, true)) = &backup {
        let _ = std::fs::remove_file(temp);
    }
    Ok(())
}

/// Switches `zenz.swz` to `target`, preserving the previously active built-in
/// model in its named file so switching back does not require re-downloading.
/// Keeps a reversible backup of the previous active file until the final
/// rename succeeds.
fn activate_model(data_dir: &Path, target: ModelKind) -> Result<(), String> {
    let source = data_dir.join(target.stored_filename());
    if !source.exists() {
        if matches!(active_model(data_dir), Some((ActiveModel::Builtin(k), _)) if k == target) {
            return Ok(());
        }
        return Err(format!("{} のファイルが見つかりません。", target.name()));
    }
    swap_in(
        data_dir,
        &source,
        Some(target),
        ActiveModel::Builtin(target),
        "モデルの切り替えに失敗しました",
    )
}

/// Removes the model's weight cache once no model is active.
fn remove_cache_without_model(data_dir: &Path) {
    if !data_dir.join("zenz.swz").exists() {
        sweet_engine::paths::remove_zenz_cache();
    }
}

/// Deletes `target` whether it is currently active or stored as inactive.
fn delete_model(data_dir: &Path, target: ModelKind) -> Result<(), String> {
    let fail = |e: std::io::Error| format!("削除できませんでした: {e}");
    if matches!(active_model(data_dir), Some((ActiveModel::Builtin(k), _)) if k == target) {
        let active = data_dir.join("zenz.swz");
        safe_remove(&active).map_err(fail)?;
        let _ = std::fs::remove_file(sweet_engine::trust::sidecar_path(&active));
        write_marker_raw(data_dir, None).map_err(fail)?;
    }
    let stored = data_dir.join(target.stored_filename());
    if stored.exists() {
        safe_remove(&stored).map_err(fail)?;
        let _ = std::fs::remove_file(sweet_engine::trust::sidecar_path(&stored));
    }
    Ok(())
}

/// Deletes the active custom model; built-in models are left untouched.
fn delete_custom_model(data_dir: &Path) -> Result<(), String> {
    let fail = |e: std::io::Error| format!("削除できませんでした: {e}");
    if matches!(active_model(data_dir), Some((ActiveModel::Custom, _))) {
        let active = data_dir.join("zenz.swz");
        safe_remove(&active).map_err(fail)?;
        let _ = std::fs::remove_file(sweet_engine::trust::sidecar_path(&active));
        write_marker_raw(data_dir, None).map_err(fail)?;
    }
    Ok(())
}

/// Activates a staged `.swz` file (from custom `.swz` or `.gguf` import) as
/// `zenz.swz`, preserving any previously active built-in model (`xsmall`/`small`)
/// and restoring the previous `zenz.swz` if the final rename fails.
fn activate_staged_custom(data_dir: &Path, staged: &Path) -> Result<(), String> {
    if !staged.exists() {
        return Err("変換後のモデルファイルが見つかりません。".into());
    }
    swap_in(
        data_dir,
        staged,
        None,
        ActiveModel::Custom,
        "モデルの適用に失敗しました",
    )
}

/// Layer tensor names in a packed model. Attention and LayerNorm sizes are
/// multiples of `n_embd` squared (`.0`) or `n_embd` (`.1`); the MLP size is
/// derived from `n_ff` because GPT-2 models may prune it.
const SWZ_LAYER_TENSORS: [(&str, usize, usize); 12] = [
    ("ln_1.weight", 0, 1),
    ("ln_1.bias", 0, 1),
    ("attn.c_attn.weight", 3, 0),
    ("attn.c_attn.bias", 0, 3),
    ("attn.c_proj.weight", 1, 0),
    ("attn.c_proj.bias", 0, 1),
    ("ln_2.weight", 0, 1),
    ("ln_2.bias", 0, 1),
    ("mlp.c_fc.weight", 0, 0),
    ("mlp.c_fc.bias", 0, 0),
    ("mlp.c_proj.weight", 0, 0),
    ("mlp.c_proj.bias", 0, 1),
];

fn align64(offset: u64) -> Option<u64> {
    offset.checked_next_multiple_of(64)
}

/// Checks that a packed `.swz` file is complete and internally consistent
/// (header, tokenizer, and every tensor range and size) before it is used.
fn validate_swz(path: &Path) -> Result<(), String> {
    use std::io::{Read, Seek, SeekFrom};
    let bad = |why: &str| format!("有効な .swz モデルファイルではありません（{why}）。");
    let mut f = crate::system::open_regular(path)
        .map_err(|e| format!("ファイルを開けませんでした: {e}"))?;
    let len = f
        .metadata()
        .map_err(|e| format!("ファイルを読み込めませんでした: {e}"))?
        .len();
    if len > MAX_SWZ_FILE_BYTES {
        return Err(bad("ファイルサイズが大きすぎます"));
    }
    let mut head = [0u8; 16];
    f.read_exact(&mut head)
        .map_err(|_| bad("ファイルが短すぎます"))?;
    let is_v2 = match &head[..8] {
        b"SWZENZ01" => false,
        b"SWZENZ02" => true,
        _ => return Err(bad("形式が違います")),
    };
    let hl = u64::from_le_bytes(head[8..16].try_into().unwrap());
    if hl > MAX_SWZ_HEADER_BYTES {
        return Err(bad("ヘッダーが大きすぎます"));
    }
    if hl > len.saturating_sub(16) {
        return Err(bad("ヘッダーが途中で切れています"));
    }
    let hl_usize = usize::try_from(hl).map_err(|_| bad("ヘッダーが大きすぎます"))?;
    let mut hdr_bytes = vec![0u8; hl_usize];
    f.read_exact(&mut hdr_bytes)
        .map_err(|_| bad("ヘッダーが途中で切れています"))?;
    let hdr: serde_json::Value =
        serde_json::from_slice(&hdr_bytes).map_err(|_| bad("ヘッダーが壊れています"))?;
    let off = 16u64
        .checked_add(hl)
        .and_then(align64)
        .ok_or_else(|| bad("ヘッダーのサイズが不正です"))?;
    f.seek(SeekFrom::Start(off))
        .map_err(|_| bad("重みが途中で切れています"))?;
    let mut nb = [0u8; 8];
    f.read_exact(&mut nb)
        .map_err(|_| bad("重みが途中で切れています"))?;
    let n = u64::from_le_bytes(nb);
    let data_off = off
        .checked_add(8)
        .and_then(align64)
        .ok_or_else(|| bad("重みのサイズが不正です"))?;
    let need = n
        .checked_mul(4)
        .and_then(|b| b.checked_add(data_off))
        .ok_or_else(|| bad("重みのサイズが不正です"))?;
    if need > len {
        return Err(bad("重みが途中で切れています"));
    }
    let raw_len = if is_v2 {
        let raw_len_off = align64(need).ok_or_else(|| bad("量子化重みの位置が不正です"))?;
        f.seek(SeekFrom::Start(raw_len_off))
            .map_err(|_| bad("量子化重みが途中で切れています"))?;
        let mut rb = [0u8; 8];
        f.read_exact(&mut rb)
            .map_err(|_| bad("量子化重みが途中で切れています"))?;
        let rl = u64::from_le_bytes(rb);
        let raw_off = raw_len_off
            .checked_add(8)
            .and_then(align64)
            .ok_or_else(|| bad("量子化重みの位置が不正です"))?;
        let raw_end = raw_off
            .checked_add(rl)
            .ok_or_else(|| bad("量子化重みのサイズが不正です"))?;
        if raw_end > len {
            return Err(bad("量子化重みが途中で切れています"));
        }
        rl
    } else {
        0
    };
    let g = |k: &str| hdr[k].as_u64().filter(|&v| v > 0);
    let (Some(e), Some(h), Some(l), Some(p), Some(v)) = (
        g("n_embd"),
        g("n_head"),
        g("n_layer"),
        g("n_positions"),
        g("vocab_size"),
    ) else {
        return Err(bad("モデル設定が不足しています"));
    };
    if e % h != 0 {
        return Err(bad("モデル設定が不正です"));
    }
    let is_llama = match hdr["arch"].as_str() {
        None | Some("gpt2") => false,
        Some("llama") => true,
        Some(_) => return Err(bad("未対応のアーキテクチャです")),
    };
    let n_kv_head = if is_llama {
        hdr["n_kv_head"].as_u64().unwrap_or(h)
    } else {
        h
    };
    let n_ff = if is_llama {
        g("n_ff").ok_or_else(|| bad("モデル設定が不足しています"))?
    } else {
        // Packed GPT-2 models may prune the FFN from 4E; older files have no
        // `n_ff` header entry and use the original width.
        match hdr["n_ff"].as_u64() {
            Some(0) => return Err(bad("モデル設定が不正です")),
            Some(n_ff) => n_ff,
            None => e
                .checked_mul(4)
                .ok_or_else(|| bad("モデル設定が不正です"))?,
        }
    };
    if n_kv_head == 0 || h % n_kv_head != 0 {
        return Err(bad("モデル設定が不正です"));
    }
    let kv_dim = (e / h)
        .checked_mul(n_kv_head)
        .ok_or_else(|| bad("モデル設定が不正です"))?;
    let qkv_dim = kv_dim
        .checked_mul(2)
        .and_then(|x| x.checked_add(e))
        .ok_or_else(|| bad("モデル設定が不正です"))?;
    let qt = if is_v2 {
        Some(
            hdr["quantized_tensors"]
                .as_object()
                .ok_or_else(|| bad("quantized_tensors がありません"))?,
        )
    } else {
        None
    };
    let check_quantized =
        |name: &str, k: u64, out_n: u64, allow_iq4: bool| -> Result<bool, String> {
            let Some(entry) = qt.and_then(|m| m.get(name)) else {
                return Ok(false);
            };
            let qtype = entry["type"]
                .as_str()
                .ok_or_else(|| bad(&format!("{name} の量子化形式が不正です")))?;
            if entry["k"].as_u64() != Some(k) || entry["n"].as_u64() != Some(out_n) {
                return Err(bad(&format!("{name} の次元が不正です")));
            }
            let expected_bytes = match qtype {
                "iq4_xs" if allow_iq4 && k > 0 && k.is_multiple_of(256) => (k / 256)
                    .checked_mul(136)
                    .and_then(|b| b.checked_mul(out_n)),
                "q8_0" if k > 0 && k.is_multiple_of(32) => {
                    (k / 32).checked_mul(34).and_then(|b| b.checked_mul(out_n))
                }
                _ => return Err(bad(&format!("{name} の量子化形式が未対応です"))),
            };
            let a = entry["range"]
                .as_array()
                .ok_or_else(|| bad(&format!("{name} の範囲が不正です")))?;
            let (Some(s), Some(t)) = (
                a.first().and_then(|x| x.as_u64()),
                a.get(1).and_then(|x| x.as_u64()),
            ) else {
                return Err(bad(&format!("{name} の範囲が不正です")));
            };
            if s > t || t > raw_len || Some(t - s) != expected_bytes {
                return Err(bad(&format!("{name} の範囲が不正です")));
            }
            Ok(true)
        };
    let check = |name: &str, elems: Option<u64>| -> Result<(), String> {
        let a = hdr["tensors"][name]
            .as_array()
            .ok_or_else(|| bad(&format!("{name} がありません")))?;
        let (Some(s), Some(t)) = (
            a.first().and_then(|x| x.as_u64()),
            a.get(1).and_then(|x| x.as_u64()),
        ) else {
            return Err(bad(&format!("{name} の範囲が不正です")));
        };
        if s > t || t > n || Some(t - s) != elems {
            return Err(bad(&format!("{name} の範囲が不正です")));
        }
        Ok(())
    };
    if !check_quantized("wte", e, v, false)? {
        check("wte", v.checked_mul(e))?;
    }
    if !check_quantized("wte_t", e, v, true)? {
        check("wte_t", v.checked_mul(e))?;
    }
    check("wpe", if is_llama { Some(0) } else { p.checked_mul(e) })?;
    check("lnf_w", Some(e))?;
    check("lnf_b", Some(if is_llama { 0 } else { e }))?;
    for i in 0..l {
        if is_llama {
            type LayerSpec<'a> = (&'a str, Option<u64>, Option<(u64, u64)>);
            let llama_layer: [LayerSpec<'_>; 12] = [
                ("ln_1.weight", Some(e), None),
                ("ln_1.bias", Some(0), None),
                (
                    "attn.c_attn.weight",
                    e.checked_mul(qkv_dim),
                    Some((e, qkv_dim)),
                ),
                ("attn.c_attn.bias", Some(0), None),
                ("attn.c_proj.weight", e.checked_mul(e), Some((e, e))),
                ("attn.c_proj.bias", Some(0), None),
                ("ln_2.weight", Some(e), None),
                ("ln_2.bias", Some(0), None),
                (
                    "mlp.c_fc.weight",
                    n_ff.checked_mul(2).and_then(|x| e.checked_mul(x)),
                    n_ff.checked_mul(2).map(|x| (e, x)),
                ),
                ("mlp.c_fc.bias", Some(0), None),
                ("mlp.c_proj.weight", n_ff.checked_mul(e), Some((n_ff, e))),
                ("mlp.c_proj.bias", Some(0), None),
            ];
            for (t, elems, qshape) in llama_layer {
                let name = format!("h.{i}.{t}");
                let ok_q = match qshape {
                    Some((qk, qn)) => check_quantized(&name, qk, qn, true)?,
                    None => false,
                };
                if !ok_q {
                    check(&name, elems)?;
                }
            }
        } else {
            for (t, sq, lin) in SWZ_LAYER_TENSORS {
                let name = format!("h.{i}.{t}");
                let qshape = match t {
                    "attn.c_attn.weight" => Some((e, qkv_dim)),
                    "attn.c_proj.weight" => Some((e, e)),
                    "mlp.c_fc.weight" => Some((e, n_ff)),
                    "mlp.c_proj.weight" => Some((n_ff, e)),
                    _ => None,
                };
                let ok_q = match qshape {
                    Some((qk, qn)) => check_quantized(&name, qk, qn, true)?,
                    None => false,
                };
                if !ok_q {
                    let elems = match t {
                        "mlp.c_fc.weight" | "mlp.c_proj.weight" => e.checked_mul(n_ff),
                        "mlp.c_fc.bias" => Some(n_ff),
                        _ => e
                            .checked_mul(e)
                            .and_then(|ee| ee.checked_mul(sq as u64))
                            .and_then(|x| x.checked_add(e * lin as u64)),
                    };
                    check(&name, elems)?;
                }
            }
        }
    }
    let hdr_bos = hdr["bos_token_id"].as_u64();
    let hdr_eos = hdr["eos_token_id"].as_u64();
    let vocab_ok = hdr["vocab"]
        .as_str()
        .and_then(|s| serde_json::from_str::<std::collections::HashMap<String, u32>>(s).ok())
        .is_some_and(|m| {
            let bos_id = hdr_bos.unwrap_or_else(|| u64::from(*m.get("<s>").unwrap_or(&1)));
            let eos_id = hdr_eos.unwrap_or_else(|| u64::from(*m.get("</s>").unwrap_or(&2)));
            !m.is_empty() && m.values().all(|&id| u64::from(id) < v) && bos_id < v && eos_id < v
        });
    if !vocab_ok || hdr["merges"].as_str().is_none() {
        return Err(bad("トークナイザーが壊れています"));
    }
    Ok(())
}

fn read_magic(path: &Path) -> Result<[u8; 8], String> {
    use std::io::Read;
    let mut f = crate::system::open_regular(path)
        .map_err(|e| format!("ファイルを開けませんでした: {e}"))?;
    let mut buf = [0u8; 8];
    f.read_exact(&mut buf)
        .map_err(|e| format!("ファイルを読み込めませんでした: {e}"))?;
    Ok(buf)
}

#[cfg(windows)]
const PACK_BIN: &str = "sweet-zenz-pack.exe";
#[cfg(not(windows))]
const PACK_BIN: &str = "sweet-zenz-pack";

fn pack_tool() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let mut candidates = vec![
        dir.join("tools").join(PACK_BIN),
        dir.join(PACK_BIN),
        dir.join("../MacOS").join(PACK_BIN),
        dir.join("../bin").join(PACK_BIN),
    ];
    if cfg!(debug_assertions) {
        candidates.push(dir.join("../release").join(PACK_BIN));
    }
    candidates.into_iter().find(|c| c.exists())
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum DownloadTarget {
    Builtin(ModelKind),
    Custom { label: String, staged: PathBuf },
}

impl DownloadTarget {
    fn display_name(&self) -> &str {
        match self {
            Self::Builtin(kind) => kind.name(),
            Self::Custom { label, .. } => label.as_str(),
        }
    }

    fn builtin(&self) -> Option<ModelKind> {
        match self {
            Self::Builtin(kind) => Some(*kind),
            Self::Custom { .. } => None,
        }
    }
}

fn applied_notice() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "次回のログインから反映されます。"
    }
    #[cfg(not(target_os = "macos"))]
    {
        "アプリを切り替えると反映されます。"
    }
}

struct CancelHandle {
    cancelled: Arc<AtomicBool>,
    child: Arc<Mutex<Option<std::process::Child>>>,
}

/// A running model download or custom model import/conversion.
pub(super) struct Download {
    target: DownloadTarget,
    log: Vec<String>,
    lines: Receiver<DownloadEvent>,
    done: Option<bool>,
    cancel: Option<CancelHandle>,
}

enum DownloadEvent {
    Output(String),
    Finished(bool),
}

impl Download {
    fn push_log(&mut self, line: String) {
        if self.log.len() >= MAX_DOWNLOAD_LOG_LINES {
            self.log.remove(0);
        }
        self.log.push(line);
    }

    fn poll(&mut self) -> Option<bool> {
        let mut finished_now = None;
        loop {
            match self.lines.try_recv() {
                Ok(DownloadEvent::Output(line)) => self.push_log(line),
                Ok(DownloadEvent::Finished(success)) => {
                    self.done = Some(success);
                    finished_now = Some(success);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    if self.done.is_none() {
                        self.push_log("バックグラウンド処理が予期せず終了しました。".into());
                        self.done = Some(false);
                        finished_now = Some(false);
                    }
                    break;
                }
            }
        }
        finished_now
    }

    fn is_busy(&self) -> bool {
        self.done.is_none()
    }
}

impl Drop for Download {
    fn drop(&mut self) {
        if self.done.is_none() {
            if let Some(cancel) = &self.cancel {
                cancel.cancelled.store(true, Ordering::Release);
                if let Some(child) = cancel
                    .child
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_mut()
                {
                    let _ = child.kill();
                }
            }
            if let DownloadTarget::Custom { staged, .. } = &self.target {
                let _ = std::fs::remove_file(staged);
            }
        }
    }
}

fn human_size(bytes: u64) -> String {
    format!("{:.0} MB", bytes as f64 / 1_000_000.0)
}

fn format_step(line: Option<&str>) -> String {
    let Some(line) = line else {
        return "準備中…".into();
    };
    if let Some(file) = line.strip_prefix("downloading ") {
        return format!("ダウンロード中: {file}");
    }
    if line.starts_with("installed ") {
        return "仕上げ処理中…".into();
    }
    line.to_string()
}

#[cfg(windows)]
const GET_ZENZ: &str = "get-zenz.ps1";
#[cfg(not(windows))]
const GET_ZENZ: &str = "get-zenz.sh";

/// The model download script: next to this program (Windows install), in
/// the app resources (macOS), `../share/sweet-ime` (Linux), or in scripts/.
fn get_zenz_script() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let mut candidates = vec![
        dir.join(GET_ZENZ),
        dir.join("../share/sweet-ime").join(GET_ZENZ),
        dir.join("../Resources").join(GET_ZENZ),
    ];
    if cfg!(debug_assertions) {
        candidates.push(dir.join("../../scripts").join(GET_ZENZ));
    }
    candidates.into_iter().find(|p| p.exists())
}

fn spawn_logged_command(
    mut command: std::process::Command,
    initial_log: Option<&str>,
    launch_err: &str,
    staged_validate: Option<PathBuf>,
    ctx: egui::Context,
) -> Result<(Receiver<DownloadEvent>, CancelHandle), String> {
    use std::io::BufRead;

    let mut child = command
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("{launch_err}: {e}"))?;
    let (tx, rx) = channel();
    if let Some(msg) = initial_log {
        let _ = tx.send(DownloadEvent::Output(msg.into()));
    }
    let out = child.stdout.take().expect("piped stdout");
    let err = child.stderr.take().expect("piped stderr");
    let cancelled = Arc::new(AtomicBool::new(false));
    let child_slot = Arc::new(Mutex::new(Some(child)));
    let cancel_worker = Arc::clone(&cancelled);
    let slot_worker = Arc::clone(&child_slot);
    let tx2 = tx.clone();
    let ctx2 = ctx.clone();
    let err_handle = std::thread::spawn(move || {
        for line in std::io::BufReader::new(err).lines().map_while(Result::ok) {
            let _ = tx2.send(DownloadEvent::Output(line));
            ctx2.request_repaint();
        }
    });
    std::thread::spawn(move || {
        for line in std::io::BufReader::new(out).lines().map_while(Result::ok) {
            let _ = tx.send(DownloadEvent::Output(line));
            ctx.request_repaint();
        }
        let _ = err_handle.join();
        let waited = slot_worker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .and_then(|mut child| child.wait().ok());
        let mut ok = !cancel_worker.load(Ordering::Acquire) && waited.is_some_and(|s| s.success());
        if let Some(staged) = &staged_validate {
            if ok && let Err(e) = validate_swz(staged) {
                let _ = tx.send(DownloadEvent::Output(e));
                ok = false;
            }
            if !ok {
                let _ = std::fs::remove_file(staged);
            }
        }
        let _ = tx.send(DownloadEvent::Finished(ok));
        ctx.request_repaint();
    });
    Ok((
        rx,
        CancelHandle {
            cancelled,
            child: child_slot,
        },
    ))
}

fn start_download(
    target: ModelKind,
    out_path: &Path,
    ctx: egui::Context,
) -> Result<Download, String> {
    let script = get_zenz_script().ok_or_else(|| format!("{GET_ZENZ} が見つかりません"))?;
    #[cfg(windows)]
    let command = {
        let mut c = crate::system::hidden_command(crate::system::windows_system_exe(
            r"WindowsPowerShell\v1.0\powershell.exe",
        ));
        c.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
            .arg(&script)
            .args(["-Model", target.repo()])
            .arg("-Out")
            .arg(out_path);
        if let Some(file) = target.gguf_file() {
            c.args(["-File", file]);
        }
        c
    };
    #[cfg(not(windows))]
    let command = {
        let mut c = crate::system::command("sh");
        c.arg(&script).arg(target.repo()).arg(out_path);
        if let Some(file) = target.gguf_file() {
            c.arg(file);
        }
        c
    };
    let (rx, cancel) =
        spawn_logged_command(command, None, "ダウンロードを開始できません", None, ctx)?;
    Ok(Download {
        target: DownloadTarget::Builtin(target),
        log: Vec::new(),
        lines: rx,
        done: None,
        cancel: Some(cancel),
    })
}

fn start_import(src_path: &Path, data_dir: &Path, ctx: egui::Context) -> Result<Download, String> {
    let ext = src_path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let label = src_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "カスタムモデル".into());
    std::fs::create_dir_all(data_dir)
        .map_err(|e| format!("モデル保存フォルダを作成できませんでした: {e}"))?;
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let staged = data_dir.join(format!(
        "zenz-import-{}-{nanos}-{seq}.swz",
        std::process::id()
    ));

    match ext.as_str() {
        "swz" => {
            let magic = read_magic(src_path)?;
            if &magic != b"SWZENZ01" && &magic != b"SWZENZ02" {
                return Err("有効な .swz モデルファイルではありません。".into());
            }
            if let (Ok(a), Ok(b)) = (
                std::fs::canonicalize(src_path),
                std::fs::canonicalize(data_dir.join("zenz.swz")),
            ) && a == b
            {
                return Err("すでにこのモデルが使用中です。".into());
            }
            let src = src_path.to_path_buf();
            let dst = staged.clone();
            let (tx, rx) = channel();
            let cancelled = Arc::new(AtomicBool::new(false));
            let cancel_worker = Arc::clone(&cancelled);
            std::thread::spawn(move || {
                use std::io::{Read, Write};
                let _ = tx.send(DownloadEvent::Output("モデルファイルをコピー中…".into()));
                ctx.request_repaint();
                let copy_res = (|| -> std::io::Result<()> {
                    let mut input = crate::system::open_regular(&src)?;
                    let meta = input.metadata()?;
                    if meta.len() > MAX_SWZ_FILE_BYTES {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "モデルファイルが大きすぎます",
                        ));
                    }
                    let mut out = std::fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(&dst)?;
                    let mut buf = vec![0u8; 256 * 1024];
                    let mut total: u64 = 0;
                    loop {
                        if cancel_worker.load(Ordering::Acquire) {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::Interrupted,
                                "キャンセルされました",
                            ));
                        }
                        let n = input.read(&mut buf)?;
                        if n == 0 {
                            break;
                        }
                        total = total.saturating_add(n as u64);
                        if total > MAX_SWZ_FILE_BYTES {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                "モデルファイルが大きすぎます",
                            ));
                        }
                        out.write_all(&buf[..n])?;
                    }
                    Ok(())
                })();
                match copy_res {
                    Ok(()) => match validate_swz(&dst) {
                        Ok(()) => {
                            let _ = tx.send(DownloadEvent::Finished(true));
                        }
                        Err(e) => {
                            let _ = std::fs::remove_file(&dst);
                            let _ = tx.send(DownloadEvent::Output(e));
                            let _ = tx.send(DownloadEvent::Finished(false));
                        }
                    },
                    Err(e) => {
                        let _ = std::fs::remove_file(&dst);
                        let _ =
                            tx.send(DownloadEvent::Output(format!("コピーに失敗しました: {e}")));
                        let _ = tx.send(DownloadEvent::Finished(false));
                    }
                }
                ctx.request_repaint();
            });
            Ok(Download {
                target: DownloadTarget::Custom { label, staged },
                log: Vec::new(),
                lines: rx,
                done: None,
                cancel: Some(CancelHandle {
                    cancelled,
                    child: Arc::new(Mutex::new(None)),
                }),
            })
        }
        "gguf" => {
            let magic = read_magic(src_path)?;
            if &magic[..4] != b"GGUF" {
                return Err("有効な .gguf モデルファイルではありません。".into());
            }
            let tool = pack_tool().ok_or_else(|| format!("{PACK_BIN} が見つかりません"))?;
            let _ = std::fs::remove_file(&staged);
            #[cfg(windows)]
            let command = {
                let mut c = crate::system::hidden_command(&tool);
                c.arg(src_path).arg(&staged);
                c
            };
            #[cfg(not(windows))]
            let command = {
                let mut c = std::process::Command::new(&tool);
                c.arg(src_path).arg(&staged);
                c
            };
            let (rx, cancel) = spawn_logged_command(
                command,
                Some("GGUF モデルを .swz へ変換中…"),
                &format!("GGUF 変換ツール ({PACK_BIN}) を起動できません"),
                Some(staged.clone()),
                ctx,
            )?;
            Ok(Download {
                target: DownloadTarget::Custom { label, staged },
                log: Vec::new(),
                lines: rx,
                done: None,
                cancel: Some(cancel),
            })
        }
        _ => Err(".swz または .gguf ファイルを選択してください。".into()),
    }
}

impl App {
    pub(super) fn poll_download(&mut self, ctx: &egui::Context) {
        let finished = self.download.as_mut().and_then(Download::poll);
        if let Some(true) = finished
            && let Some(download) = self.download.take()
        {
            invalidate_inventory_cache(ctx);
            let target = download.target.clone();
            drop(download);
            if let Some(dir) = paths::data_dir() {
                match target {
                    DownloadTarget::Builtin(kind) => match activate_model(&dir, kind) {
                        Ok(()) => {
                            self.status = Some((
                                format!("{} を導入しました。{}", kind.name(), applied_notice()),
                                true,
                            ));
                        }
                        Err(e) => self.status = Some((e, false)),
                    },
                    DownloadTarget::Custom { label, staged } => {
                        match activate_staged_custom(&dir, &staged) {
                            Ok(()) => {
                                self.import_model_path.clear();
                                self.import_model_source = None;
                                self.status = Some((
                                    format!("{label} をインポートしました。{}", applied_notice()),
                                    true,
                                ));
                            }
                            Err(e) => {
                                let _ = std::fs::remove_file(&staged);
                                self.status = Some((e, false));
                            }
                        }
                    }
                }
            }
        }
    }

    pub(super) fn neural_page(&mut self, ui: &mut egui::Ui) {
        let data_dir = paths::data_dir();
        let inv = cached_models(ui.ctx(), data_dir.as_deref());

        let mut changed = false;
        card_group(ui, |ui| {
            setting_row(
                ui,
                "AI 変換を使う",
                "文脈に合わせてニューラル言語モデル (zenz) で変換候補を選び直します。",
                |ui| {
                    changed |= toggle(ui, &mut self.opts.neural).changed();
                },
            );
            if self.opts.neural && !inv.has_active() {
                setting_divider(ui);
                Frame::new()
                    .inner_margin(sweet_ui::margin(sweet_ui::metrics::M, sweet_ui::metrics::M))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(
                                "現在モデルが未選択のため、辞書のみで変換しています。下からモデルをダウンロードしてください。",
                            )
                            .small()
                            .color(ui.visuals().warn_fg_color),
                        );
                    });
            }
        });

        section_header(ui, "動作");
        card_group(ui, |ui| {
            setting_row(
                ui,
                "ライブ変換の待機時間（デバウンス）",
                "高速入力時のちらつきを抑えるため、AI ライブ変換を始める前に少し待ちます。0 ms でオフ。AI 変換と、入力ページのライブ変換がオンのときに使います。",
                |ui| {
                    ui.add_enabled_ui(self.opts.neural && self.opts.live_conversion, |ui| {
                        ui.spacing_mut().slider_width = 140.0;
                        let resp = sweet_ui::slider(
                            ui,
                            egui::Slider::new(
                                &mut self.opts.live_debounce_ms,
                                0..=sweet_engine::Options::MAX_LIVE_DEBOUNCE_MS,
                            )
                            .step_by(10.0)
                            .suffix(" ms"),
                        );
                        if resp.drag_stopped() || (resp.changed() && !resp.dragged()) {
                            changed = true;
                        }
                        if self.opts.live_debounce_ms == 0 {
                            ui.label(RichText::new("オフ").small().weak());
                        }
                    });
                },
            );
            setting_divider(ui);
            setting_row(
                ui,
                "高負荷時に自動で低負荷モードにする",
                "PC の CPU やメモリの負荷が高いとき、AI ライブ変換・並列スレッド数・誤字補正時間・アニメーションを自動で抑えます。",
                |ui| {
                    changed |= toggle(ui, &mut self.opts.auto_low_load).changed();
                },
            );
        });
        if changed {
            self.save();
        }

        section_header(ui, "使用するモデル");

        let busy = self.download.as_ref().is_some_and(Download::is_busy);
        let downloading_kind = self
            .download
            .as_ref()
            .filter(|d| d.is_busy())
            .and_then(|d| d.target.builtin());
        let accent = ui.visuals().selection.bg_fill;
        let subtle_fill = ui.visuals().widgets.inactive.weak_bg_fill;
        let subtle_ink = ui.visuals().text_color();

        let mut action: Option<ModelAction> = None;

        card_group(ui, |ui| {
            if inv.legacy_active {
                setting_row(
                    ui,
                    "旧 sweet-zenz モデルを使用中",
                    "バージョンを確認できませんでした。設定を開き直すと再確認します。",
                    |_| {},
                );
                setting_divider(ui);
            }
            let shown = ModelKind::ALL
                .into_iter()
                .filter(|&kind| !kind.legacy() || inv.slot(kind) != ModelSlot::NotInstalled);
            for (idx, kind) in shown.enumerate() {
                if idx > 0 {
                    setting_divider(ui);
                }
                let slot = inv.slot(kind);
                let is_downloading = downloading_kind == Some(kind);
                setting_row_custom(
                    ui,
                    ("neural_model", kind.repo()),
                    |ui| {
                        ui.spacing_mut().item_spacing.y = 4.0;
                        title_with_chips(
                            ui,
                            RichText::new(kind.name()).size(15.5).strong(),
                            |row| {
                                match slot {
                                    ModelSlot::Active(_) => row.badge(
                                        "使用中",
                                        sweet_ui::accent_button_fill(accent),
                                        Color32::WHITE,
                                    ),
                                    ModelSlot::Downloaded(_) => {
                                        row.badge("ダウンロード済み", subtle_fill, subtle_ink)
                                    }
                                    ModelSlot::NotInstalled => row.note("未導入"),
                                }
                                if kind.recommended() {
                                    row.badge("おすすめ", subtle_fill, subtle_ink);
                                }
                            },
                        );
                        ui.label(RichText::new(kind.summary()).small().weak());
                        if let ModelSlot::Active(sz) | ModelSlot::Downloaded(sz) = slot {
                            ui.label(
                                RichText::new(format!("ディスク使用量: {}", human_size(sz)))
                                    .small()
                                    .weak(),
                            );
                        }
                    },
                    |ui| {
                        if is_downloading {
                            ui.label(RichText::new("ダウンロード中…").small().weak());
                            ui.spinner();
                        } else {
                            match slot {
                                ModelSlot::Active(_) => {
                                    if ui.add_enabled(!busy, egui::Button::new("削除")).clicked()
                                    {
                                        action = Some(ModelAction::Delete(kind));
                                    }
                                }
                                ModelSlot::Downloaded(_) => {
                                    if ui.add_enabled(!busy, egui::Button::new("削除")).clicked()
                                    {
                                        action = Some(ModelAction::Delete(kind));
                                    }
                                    let use_btn = sweet_ui::accent_button(ui, "このモデルを使う");
                                    if ui.add_enabled(!busy, use_btn).clicked() {
                                        action = Some(ModelAction::Activate(kind));
                                    }
                                }
                                ModelSlot::NotInstalled => {
                                    if ui
                                        .add_enabled(
                                            !busy,
                                            sweet_ui::accent_button(ui, "ダウンロードして使う"),
                                        )
                                        .clicked()
                                    {
                                        action = Some(ModelAction::Download(kind));
                                    }
                                }
                            }
                        }
                    },
                );
            }

            if let Some(sz) = inv.custom_active {
                setting_divider(ui);
                setting_row_custom(
                    ui,
                    "neural_custom_model",
                    |ui| {
                        ui.spacing_mut().item_spacing.y = 4.0;
                        title_with_chips(
                            ui,
                            RichText::new("カスタムモデル (zenz.swz)")
                                .size(15.5)
                                .strong(),
                            |row| {
                                row.badge(
                                    "使用中",
                                    sweet_ui::accent_button_fill(accent),
                                    Color32::WHITE,
                                )
                            },
                        );
                        ui.label(
                            RichText::new(format!("ディスク使用量: {}", human_size(sz)))
                                .small()
                                .weak(),
                        );
                    },
                    |ui| {
                        if ui.add_enabled(!busy, egui::Button::new("削除")).clicked() {
                            action = Some(ModelAction::DeleteCustom);
                        }
                    },
                );
            }
        });

        if let Some(act) = action {
            invalidate_inventory_cache(ui.ctx());
            match (act, data_dir.as_deref()) {
                (ModelAction::Activate(kind), Some(dir)) => match activate_model(dir, kind) {
                    Ok(()) => {
                        self.status = Some((
                            format!("{} に切り替えました。{}", kind.name(), applied_notice()),
                            true,
                        ));
                    }
                    Err(e) => self.status = Some((e, false)),
                },
                (ModelAction::Download(kind), Some(dir)) => {
                    let out = dir.join(kind.stored_filename());
                    match start_download(kind, &out, ui.ctx().clone()) {
                        Ok(d) => self.download = Some(d),
                        Err(e) => self.status = Some((e, false)),
                    }
                }
                (ModelAction::Delete(kind), Some(dir)) => match delete_model(dir, kind) {
                    Ok(()) => {
                        remove_cache_without_model(dir);
                        if self
                            .download
                            .as_ref()
                            .is_some_and(|d| d.target.builtin() == Some(kind) && !d.is_busy())
                        {
                            self.download = None;
                        }
                        self.status = Some((format!("{} を削除しました。", kind.name()), true));
                    }
                    Err(e) => self.status = Some((e, false)),
                },
                (ModelAction::DeleteCustom, Some(dir)) => match delete_custom_model(dir) {
                    Ok(()) => {
                        remove_cache_without_model(dir);
                        self.status = Some(("カスタムモデルを削除しました。".into(), true));
                    }
                    Err(e) => self.status = Some((e, false)),
                },
                (_, None) => {
                    self.status =
                        Some(("モデル保存フォルダを取得できませんでした。".into(), false));
                }
            }
        }

        // Accept drag-and-drop of `.swz` or `.gguf` files onto the AI page.
        let dropped: Option<PathBuf> = ui.ctx().input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .find(|p| {
                    p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                        e.eq_ignore_ascii_case("swz") || e.eq_ignore_ascii_case("gguf")
                    })
                })
        });
        // Ignore drops while an import runs so its completion cannot clear a
        // newer selection. Keep the native path for non-UTF-8 file names.
        if !busy && let Some(path) = dropped {
            self.import_model_path = path.to_string_lossy().into_owned();
            self.import_model_source = Some(path);
        }

        section_header(ui, "カスタムモデルのインポート");
        card_frame(ui).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(
                    "ローカルの zenz モデルファイル（.swz、または GPT-2 / LLaMA 形式でリトルエンディアンの .gguf）を読み込んで AI 変換に使います。ファイルをこのウィンドウへドラッグ＆ドロップしても指定できます。",
                )
                .small()
                .weak(),
            );
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let field_w = (ui.available_width() - 180.0).max(160.0);
                let edit = ui.add_enabled(
                    !busy,
                    egui::TextEdit::singleline(&mut self.import_model_path)
                        .hint_text("モデルファイルのパス (.swz / .gguf)")
                        .desired_width(field_w),
                );
                if edit.changed() {
                    self.import_model_source = None;
                }
                let trimmed = self.import_model_path.trim().trim_matches('"').to_string();
                if ui
                    .add_enabled(
                        !busy && !trimmed.is_empty(),
                        sweet_ui::accent_button(ui, "インポートして使う"),
                    )
                    .clicked()
                {
                    match data_dir.as_deref() {
                        Some(dir) => match start_import(
                            &self
                                .import_model_source
                                .clone()
                                .unwrap_or_else(|| PathBuf::from(&trimmed)),
                            dir,
                            ui.ctx().clone(),
                        ) {
                            Ok(d) => self.download = Some(d),
                            Err(e) => self.status = Some((e, false)),
                        },
                        None => {
                            self.status = Some((
                                "モデル保存フォルダを取得できませんでした。".into(),
                                false,
                            ));
                        }
                    }
                }
            });
        });

        if let Some(d) = &self.download {
            let mut dismiss = false;
            card_frame(ui).show(ui, |ui| {
                ui.set_width(ui.available_width());
                match d.done {
                    None => {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(format!(
                                "{} — {}",
                                d.target.display_name(),
                                format_step(d.log.last().map(String::as_str))
                            ));
                        });
                    }
                    Some(false) => {
                        ui.horizontal(|ui| {
                            ui.colored_label(
                                ui.visuals().error_fg_color,
                                format!("{} の処理に失敗しました:", d.target.display_name()),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.button("閉じる").clicked() {
                                        dismiss = true;
                                    }
                                },
                            );
                        });
                        for l in d.log.iter().rev().take(10).rev() {
                            ui.label(RichText::new(l).small().monospace());
                        }
                    }
                    Some(true) => {}
                }
            });
            if dismiss {
                self.download = None;
            }
        }

        ui.add_space(4.0);
        ui.label(
            RichText::new(
                "zenz モデル（作者: Miwa Keita、ライセンス: CC BY-SA 4.0）と、zenz v3.1 small を追加学習した sweet-zenz モデル（ライセンス: CC BY-SA 4.0）は Sweet IME には同梱されず、Hugging Face からダウンロードして変換します。複数モデルを導入しておくと再ダウンロードなしで切り替えられます。",
            )
            .small()
            .weak(),
        );
        ui.horizontal_wrapped(|ui| {
            ui.hyperlink_to("xsmall モデルページ", ModelKind::Xsmall.url());
            ui.label(RichText::new("·").weak());
            ui.hyperlink_to("zenz v3.1 small モデルページ", ModelKind::Small.url());
            ui.label(RichText::new("·").weak());
            ui.hyperlink_to("sweet-zenz モデルページ", ModelKind::SweetSmall.url());
        });
        if let Some(dir) = &data_dir
            && ui.button("モデルフォルダを開く").clicked()
        {
            let _ = std::fs::create_dir_all(dir);
            super::open_folder(dir);
        }
    }
}

enum ModelAction {
    Activate(ModelKind),
    Download(ModelKind),
    Delete(ModelKind),
    DeleteCustom,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "sweet-settings-neural-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_sized(path: &Path, size: u64) {
        let f = std::fs::File::create(path).unwrap();
        f.set_len(size).unwrap();
    }

    #[test]
    fn classify_identifies_xsmall_small_and_custom() {
        assert_eq!(classify_swz_size(97_800_000), Some(ModelKind::Xsmall));
        assert_eq!(classify_swz_size(380_000_000), Some(ModelKind::Small));
        assert_eq!(classify_swz_size(12_000_000), None);
    }

    #[test]
    fn activate_swaps_and_preserves_previous_model_and_delete_removes_either() {
        let dir = temp_dir("swap");
        write_sized(&dir.join("zenz.swz"), 380_000_000);
        write_sized(&dir.join(ModelKind::Xsmall.stored_filename()), 98_000_000);

        let inv = inspect_models(&dir);
        assert_eq!(inv.small, ModelSlot::Active(380_000_000));
        assert_eq!(inv.xsmall, ModelSlot::Downloaded(98_000_000));

        // Switching to xsmall preserves small as zenz-small.swz.
        activate_model(&dir, ModelKind::Xsmall).unwrap();
        let inv = inspect_models(&dir);
        assert_eq!(inv.xsmall, ModelSlot::Active(98_000_000));
        assert_eq!(inv.small, ModelSlot::Downloaded(380_000_000));

        // Deleting inactive small removes only small.
        delete_model(&dir, ModelKind::Small).unwrap();
        let inv = inspect_models(&dir);
        assert_eq!(inv.xsmall, ModelSlot::Active(98_000_000));
        assert_eq!(inv.small, ModelSlot::NotInstalled);

        // Deleting active xsmall removes zenz.swz.
        delete_model(&dir, ModelKind::Xsmall).unwrap();
        let inv = inspect_models(&dir);
        assert_eq!(inv.xsmall, ModelSlot::NotInstalled);
        assert!(!inv.has_active());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sweet_zenz_and_small_switch_although_they_have_the_same_size() {
        let dir = temp_dir("sweet-small");
        let write = |path: &Path, byte: u8| {
            use std::io::Write;
            let mut f = std::fs::File::create(path).unwrap();
            f.write_all(&[byte; 4096]).unwrap();
            f.set_len(380_000_000).unwrap();
        };
        // An older install: small is active without a marker.
        write(&dir.join("zenz.swz"), 1);
        write(&dir.join(ModelKind::SweetSmall.stored_filename()), 2);
        let inv = inspect_models(&dir);
        assert_eq!(inv.small, ModelSlot::Active(380_000_000));
        assert_eq!(inv.sweet_small, ModelSlot::Downloaded(380_000_000));

        activate_model(&dir, ModelKind::SweetSmall).unwrap();
        let inv = inspect_models(&dir);
        assert_eq!(inv.sweet_small, ModelSlot::Active(380_000_000));
        assert_eq!(inv.small, ModelSlot::Downloaded(380_000_000));

        activate_model(&dir, ModelKind::Small).unwrap();
        let inv = inspect_models(&dir);
        assert_eq!(inv.small, ModelSlot::Active(380_000_000));
        assert_eq!(inv.sweet_small, ModelSlot::Downloaded(380_000_000));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_sweet_zenz_files_get_their_version_names() {
        let dir = temp_dir("legacy-sweet");
        let write = |path: &Path, byte: u8| {
            use std::io::Write;
            let mut f = std::fs::File::create(path).unwrap();
            f.write_all(&[byte; 4096]).unwrap();
            f.set_len(380_000_000).unwrap();
        };
        // v1.2 is active under the old marker label; v1 is stored under the old name.
        write(&dir.join("zenz.swz"), 12);
        write(&dir.join(LEGACY_SWEET_FILE), 1);
        let fp = file_fingerprint(&dir.join("zenz.swz")).unwrap();
        write_marker_raw(
            &dir,
            Some(&format!("{LEGACY_SWEET_LABEL} {} {}", fp.0, fp.1)),
        )
        .unwrap();
        let is_v12 = |path: &Path| Some(std::fs::read(path).unwrap()[0] == 12);
        migrate_legacy_sweet(&dir, is_v12);
        assert!(!dir.join(LEGACY_SWEET_FILE).exists());
        let inv = inspect_models(&dir);
        assert_eq!(inv.sweet_small, ModelSlot::Active(380_000_000));
        assert_eq!(inv.sweet_small_v1, ModelSlot::Downloaded(380_000_000));
        assert_eq!(inv.small, ModelSlot::NotInstalled);

        // A stored v1.2 under the old name becomes v1.2, which can then be activated.
        let dir2 = temp_dir("legacy-sweet-stored");
        write(&dir2.join(LEGACY_SWEET_FILE), 12);
        migrate_legacy_sweet(&dir2, is_v12);
        assert_eq!(
            inspect_models(&dir2).sweet_small,
            ModelSlot::Downloaded(380_000_000)
        );
        activate_model(&dir2, ModelKind::SweetSmall).unwrap();
        assert_eq!(
            inspect_models(&dir2).sweet_small,
            ModelSlot::Active(380_000_000)
        );

        // A model that cannot be read keeps its legacy name.
        let dir3 = temp_dir("legacy-sweet-unreadable");
        write(&dir3.join(LEGACY_SWEET_FILE), 1);
        migrate_legacy_sweet(&dir3, |_| None);
        assert!(dir3.join(LEGACY_SWEET_FILE).exists());
        let _ = std::fs::remove_file(dir3.join(LEGACY_SWEET_FILE));

        // An active one keeps its legacy label, is not taken for small, and
        // goes back to the legacy name when another model is activated.
        write(&dir3.join("zenz.swz"), 1);
        write(&dir3.join(ModelKind::Small.stored_filename()), 3);
        let fp = file_fingerprint(&dir3.join("zenz.swz")).unwrap();
        write_marker_raw(
            &dir3,
            Some(&format!("{LEGACY_SWEET_LABEL} {} {}", fp.0, fp.1)),
        )
        .unwrap();
        migrate_legacy_sweet(&dir3, |_| None);
        let inv = inspect_models(&dir3);
        assert!(inv.legacy_active);
        assert!(inv.has_active());
        assert_eq!(inv.sweet_small, ModelSlot::NotInstalled);
        assert_eq!(inv.small, ModelSlot::Downloaded(380_000_000));
        activate_model(&dir3, ModelKind::Small).unwrap();
        assert_eq!(std::fs::read(dir3.join(LEGACY_SWEET_FILE)).unwrap()[0], 1);
        assert_eq!(std::fs::read(dir3.join("zenz.swz")).unwrap()[0], 3);

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&dir2);
        let _ = std::fs::remove_dir_all(&dir3);
    }

    #[test]
    fn the_packed_v12_model_is_recognized_by_its_hash() {
        let dir = temp_dir("v12-hash");
        let path = dir.join("model.swz");
        std::fs::write(&path, b"not the model").unwrap();
        assert_eq!(is_sweet_v12(&path), Some(false));
        assert_eq!(is_sweet_v12(&dir.join("missing.swz")), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn custom_import_in_builtin_size_range_keeps_builtin_separate() {
        let dir = temp_dir("custom-identity");
        write_sized(&dir.join("zenz.swz"), 98_000_000);
        let staged = dir.join("zenz-custom-import.swz");
        write_sized(&staged, 99_000_000);

        activate_staged_custom(&dir, &staged).unwrap();
        let inv = inspect_models(&dir);
        assert_eq!(inv.custom_active, Some(99_000_000));
        assert_eq!(inv.xsmall, ModelSlot::Downloaded(98_000_000));

        // Deleting xsmall leaves the custom model alone.
        write_sized(&staged, 99_500_000);
        delete_model(&dir, ModelKind::Xsmall).unwrap();
        let inv = inspect_models(&dir);
        assert_eq!(inv.custom_active, Some(99_000_000));
        assert_eq!(inv.xsmall, ModelSlot::NotInstalled);

        // A second custom import replaces the first without touching built-ins.
        write_sized(&dir.join(ModelKind::Xsmall.stored_filename()), 98_000_000);
        activate_staged_custom(&dir, &staged).unwrap();
        let inv = inspect_models(&dir);
        assert_eq!(inv.custom_active, Some(99_500_000));
        assert_eq!(inv.xsmall, ModelSlot::Downloaded(98_000_000));

        // Switching back to the built-in works and clears the custom model.
        activate_model(&dir, ModelKind::Xsmall).unwrap();
        let inv = inspect_models(&dir);
        assert_eq!(inv.xsmall, ModelSlot::Active(98_000_000));
        assert_eq!(inv.custom_active, None);
        delete_custom_model(&dir).unwrap();
        assert_eq!(inspect_models(&dir).xsmall, ModelSlot::Active(98_000_000));

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn tiny_swz_with_vocab(path: &Path, vocab: &str, truncate: bool) {
        tiny_swz_custom(path, vocab, truncate, None);
    }

    fn tiny_swz_custom(path: &Path, vocab: &str, truncate: bool, n_ff: Option<u64>) {
        let (e, l, p, v) = (4u64, 1u64, 2u64, 2u64);
        let n_ff = n_ff.unwrap_or(e * 4);
        let mut tensors = serde_json::Map::new();
        let mut at = 0u64;
        let mut add = |name: String, n: u64| {
            tensors.insert(name, serde_json::json!([at, at + n]));
            at += n;
        };
        add("wte".into(), v * e);
        add("wte_t".into(), v * e);
        add("wpe".into(), p * e);
        add("lnf_w".into(), e);
        add("lnf_b".into(), e);
        for i in 0..l {
            for (t, sq, lin) in SWZ_LAYER_TENSORS {
                let n = match t {
                    "mlp.c_fc.weight" | "mlp.c_proj.weight" => e * n_ff,
                    "mlp.c_fc.bias" => n_ff,
                    _ => e * e * sq as u64 + e * lin as u64,
                };
                add(format!("h.{i}.{t}"), n);
            }
        }
        let n = at;
        let mut hdr = serde_json::json!({
            "n_embd": e, "n_head": 2, "n_layer": l, "n_positions": p, "vocab_size": v,
            "eps": 1e-5, "tensors": tensors, "vocab": vocab, "merges": "",
        });
        if n_ff != e * 4 {
            hdr.as_object_mut()
                .unwrap()
                .insert("n_ff".to_string(), serde_json::json!(n_ff));
        }
        let hb = serde_json::to_vec(&hdr).unwrap();
        let mut buf = b"SWZENZ01".to_vec();
        buf.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        buf.extend_from_slice(&hb);
        buf.resize(buf.len().div_ceil(64) * 64, 0);
        buf.extend_from_slice(&n.to_le_bytes());
        buf.resize(buf.len().div_ceil(64) * 64, 0);
        buf.resize(buf.len() + n as usize * 4, 0);
        if truncate {
            buf.truncate(buf.len() - 4);
        }
        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn validate_swz_accepts_complete_and_rejects_bad_files() {
        let dir = temp_dir("validate");
        let ok = dir.join("ok.swz");
        let short = dir.join("short.swz");
        let oob_vocab = dir.join("oob.swz");
        let no_eos = dir.join("no-eos.swz");
        tiny_swz_with_vocab(&ok, "{\"a\":0,\"</s>\":1}", false);
        tiny_swz_with_vocab(&short, "{\"a\":0,\"</s>\":1}", true);
        tiny_swz_with_vocab(&oob_vocab, "{\"a\":2,\"</s>\":1}", false);
        // Without an explicit </s>, the runtime default of 2 is out of range.
        tiny_swz_with_vocab(&no_eos, "{\"a\":0,\"b\":1}", false);
        assert!(validate_swz(&ok).is_ok());
        assert!(validate_swz(&short).is_err());
        assert!(validate_swz(&oob_vocab).is_err());
        assert!(validate_swz(&no_eos).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_swz_accepts_a_pruned_gpt2_ffn() {
        let dir = temp_dir("validate-ffn");
        let ok = dir.join("ffn.swz");
        tiny_swz_custom(&ok, "{\"a\":0,\"</s>\":1}", false, Some(8));
        assert!(validate_swz(&ok).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_swz_accepts_swzenz02_quantized_model_and_rejects_truncation() {
        let dir = temp_dir("validate-v2");
        let ok = dir.join("v2.swz");
        let short = dir.join("v2-short.swz");
        let (e, n_ff, l, p, v) = (256u64, 256u64, 1u64, 4u64, 2u64);
        let mut tensors = serde_json::Map::new();
        let mut at = 0u64;
        let mut add_f32 = |name: String, n: u64| {
            tensors.insert(name, serde_json::json!([at, at + n]));
            at += n;
        };
        add_f32("wte".into(), 0);
        add_f32("wte_t".into(), 0);
        add_f32("wpe".into(), p * e);
        add_f32("lnf_w".into(), e);
        add_f32("lnf_b".into(), e);
        for i in 0..l {
            for (t, _, lin) in SWZ_LAYER_TENSORS {
                let n = match t {
                    "attn.c_attn.weight" | "attn.c_proj.weight" | "mlp.c_fc.weight"
                    | "mlp.c_proj.weight" => 0,
                    "mlp.c_fc.bias" => n_ff,
                    _ => e * lin as u64,
                };
                add_f32(format!("h.{i}.{t}"), n);
            }
        }
        let mut qmap = serde_json::Map::new();
        let mut raw_at = 0u64;
        let mut add_q = |name: String, qtype: &str, k: u64, out_n: u64, bytes: u64| -> (u64, u64) {
            let s = raw_at;
            raw_at += bytes;
            qmap.insert(
                name,
                serde_json::json!({
                    "type": qtype, "k": k, "n": out_n, "range": [s, raw_at],
                }),
            );
            (s, raw_at)
        };
        let (ws, we) = add_q("wte".into(), "q8_0", e, v, (e / 32) * 34 * v);
        add_q(
            "h.0.attn.c_attn.weight".into(),
            "iq4_xs",
            e,
            3 * e,
            (e / 256) * 136 * 3 * e,
        );
        add_q(
            "h.0.attn.c_proj.weight".into(),
            "iq4_xs",
            e,
            e,
            (e / 256) * 136 * e,
        );
        add_q(
            "h.0.mlp.c_fc.weight".into(),
            "iq4_xs",
            e,
            n_ff,
            (e / 256) * 136 * n_ff,
        );
        add_q(
            "h.0.mlp.c_proj.weight".into(),
            "iq4_xs",
            n_ff,
            e,
            (n_ff / 256) * 136 * e,
        );
        qmap.insert(
            "wte_t".into(),
            serde_json::json!({ "type": "q8_0", "k": e, "n": v, "range": [ws, we] }),
        );

        let hdr = serde_json::json!({
            "n_embd": e, "n_head": 4, "n_layer": l, "n_positions": p, "vocab_size": v,
            "n_ff": n_ff, "eps": 1e-5, "tensors": tensors, "quantized_tensors": qmap,
            "vocab": "{\"a\":0,\"</s>\":1}", "merges": "",
        });
        let hb = serde_json::to_vec(&hdr).unwrap();
        let mut buf = b"SWZENZ02".to_vec();
        buf.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        buf.extend_from_slice(&hb);
        buf.resize(buf.len().div_ceil(64) * 64, 0);
        buf.extend_from_slice(&at.to_le_bytes());
        buf.resize(buf.len().div_ceil(64) * 64, 0);
        buf.resize(buf.len() + at as usize * 4, 0);
        buf.resize(buf.len().div_ceil(64) * 64, 0);
        buf.extend_from_slice(&raw_at.to_le_bytes());
        buf.resize(buf.len().div_ceil(64) * 64, 0);
        buf.resize(buf.len() + raw_at as usize, 0);
        std::fs::write(&ok, &buf).unwrap();
        buf.truncate(buf.len() - 8);
        std::fs::write(&short, &buf).unwrap();

        assert!(validate_swz(&ok).is_ok());
        assert!(validate_swz(&short).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stale_marker_ignored_after_external_replacement_and_marker_failure_rolls_back() {
        let dir = temp_dir("marker-safety");
        write_sized(&dir.join("zenz.swz"), 98_000_000);
        let staged = dir.join("staged.swz");
        write_sized(&staged, 99_000_000);
        activate_staged_custom(&dir, &staged).unwrap();
        assert_eq!(inspect_models(&dir).custom_active, Some(99_000_000));

        // Simulate external replacement (e.g. get-zenz.sh writing a built-in small).
        write_sized(&dir.join("zenz.swz"), 380_000_000);
        let inv = inspect_models(&dir);
        assert_eq!(inv.small, ModelSlot::Active(380_000_000));
        assert_eq!(inv.custom_active, None);

        // Simulate unwritable marker by replacing it with a directory; swap must roll back.
        let marker = dir.join(ACTIVE_MARKER);
        let _ = std::fs::remove_file(&marker);
        std::fs::create_dir(&marker).unwrap();
        assert!(activate_model(&dir, ModelKind::Xsmall).is_err());
        assert_eq!(inspect_models(&dir).small, ModelSlot::Active(380_000_000));
        assert_eq!(
            inspect_models(&dir).xsmall,
            ModelSlot::Downloaded(98_000_000)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_swz_rejects_oversized_header_and_overflowing_offsets() {
        let dir = temp_dir("validate-limits");

        let huge_hdr = dir.join("huge-hdr.swz");
        let mut buf = b"SWZENZ01".to_vec();
        buf.extend_from_slice(&(MAX_SWZ_HEADER_BYTES + 1).to_le_bytes());
        buf.extend_from_slice(&[0u8; 64]);
        std::fs::write(&huge_hdr, &buf).unwrap();
        assert!(validate_swz(&huge_hdr).is_err());

        let overflow = dir.join("overflow.swz");
        let hdr = br#"{"n_embd":4,"n_head":2,"n_layer":1,"n_positions":2,"vocab_size":2,"eps":1e-5,"tensors":{},"vocab":"{\"a\":0,\"</s>\":1}","merges":""}"#;
        let mut buf = b"SWZENZ01".to_vec();
        buf.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        buf.extend_from_slice(hdr);
        buf.resize(buf.len().div_ceil(64) * 64, 0);
        buf.extend_from_slice(&(u64::MAX / 2).to_le_bytes());
        buf.resize(buf.len().div_ceil(64) * 64, 0);
        std::fs::write(&overflow, &buf).unwrap();
        assert!(validate_swz(&overflow).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
