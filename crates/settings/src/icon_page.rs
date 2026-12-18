//! Icon settings: the Windows taskbar's input mode icon ("あ" / "A") and
//! the settings app's own window icon, each from a few built-in looks or
//! the user's PNG images.

use std::collections::HashMap;
use std::path::Path;

use eframe::egui::{
    self, Color32, ColorImage, CornerRadius, Sense, Stroke, StrokeKind, TextureHandle,
    TextureOptions, vec2,
};
#[cfg(windows)]
use sweet_engine::ModeIconStyle;
use sweet_engine::paths::{self, IconFile, MAX_ICON_BYTES, MAX_ICON_SIDE};
use sweet_engine::{AppIconStyle, Options};
use sweet_ui::metrics::RADIUS_CARD;
use sweet_ui::{eframe, setting_divider, setting_row};

/// The settings app's window icon for `style`. A missing or unreadable
/// custom image falls back to the bundled icon.
pub fn app_icon(style: AppIconStyle) -> egui::IconData {
    let base = sweet_ui::app_icon();
    match style {
        AppIconStyle::Default => base,
        // The bundled icon is strawberry pink (hue about 335°).
        AppIconStyle::Mint => recolor(base, Tint::Hue(185.0)),
        AppIconStyle::Soda => recolor(base, Tint::Hue(230.0)),
        AppIconStyle::Lavender => recolor(base, Tint::Hue(295.0)),
        AppIconStyle::Mono => recolor(base, Tint::Gray),
        AppIconStyle::Custom => custom_app_icon().unwrap_or(base),
    }
}

fn custom_app_icon() -> Option<egui::IconData> {
    let bytes = read_png(&paths::icon_file(IconFile::App)?).ok()?;
    eframe::icon_data::from_png_bytes(&bytes).ok()
}

#[derive(Clone, Copy)]
enum Tint {
    /// Rotate the hue by this many degrees.
    Hue(f32),
    Gray,
}

/// Recolours `icon`. White and grey parts (icing, outlines) keep their
/// colour because they have no saturation to rotate.
fn recolor(mut icon: egui::IconData, tint: Tint) -> egui::IconData {
    for px in icon.rgba.as_chunks_mut::<4>().0 {
        let [r, g, b] = [px[0], px[1], px[2]].map(|c| f32::from(c) / 255.0);
        let (r, g, b) = match tint {
            Tint::Gray => {
                let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                (y, y, y)
            }
            Tint::Hue(degrees) => {
                let (h, s, v) = rgb_to_hsv(r, g, b);
                hsv_to_rgb((h + degrees).rem_euclid(360.0), s, v)
            }
        };
        for (dst, c) in px.iter_mut().zip([r, g, b]) {
            *dst = (c * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    icon
}

fn rgb_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max = r.max(g).max(b);
    let d = max - r.min(g).min(b);
    let h = if d == 0.0 {
        0.0
    } else if max == r {
        60.0 * ((g - b) / d).rem_euclid(6.0)
    } else if max == g {
        60.0 * ((b - r) / d + 2.0)
    } else {
        60.0 * ((r - g) / d + 4.0)
    };
    let s = if max == 0.0 { 0.0 } else { d / max };
    (h, s, max)
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
    let c = v * s;
    let x = c * (1.0 - ((h / 60.0).rem_euclid(2.0) - 1.0).abs());
    let (r, g, b) = match (h / 60.0) as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = v - c;
    (r + m, g + m, b + m)
}

/// Reads a PNG image the user chose and checks that the text service and
/// the settings app can use it.
fn read_png(path: &Path) -> Result<Vec<u8>, String> {
    let len = std::fs::metadata(path)
        .map_err(|e| format!("画像を読み込めませんでした: {e}"))?
        .len();
    if len > MAX_ICON_BYTES {
        return Err("画像が大きすぎます。2 MB までの PNG 画像を選んでください。".into());
    }
    let bytes = std::fs::read(path).map_err(|e| format!("画像を読み込めませんでした: {e}"))?;
    let icon = eframe::icon_data::from_png_bytes(&bytes)
        .map_err(|_| "PNG 画像として読み込めませんでした。".to_string())?;
    if icon.width == 0 || icon.height == 0 {
        return Err("画像が空です。".into());
    }
    if icon.width > MAX_ICON_SIDE || icon.height > MAX_ICON_SIDE {
        return Err(format!(
            "画像の幅と高さは {MAX_ICON_SIDE} ピクセルまでにしてください。"
        ));
    }
    Ok(bytes)
}

fn pick_png(title: &str) -> Option<std::path::PathBuf> {
    rfd::FileDialog::new()
        .set_title(title)
        .add_filter("PNG 画像", &["png"])
        .pick_file()
}

/// What the icon section changed this frame.
#[derive(Default)]
pub struct Changes {
    /// `Options` changed and must be saved.
    pub options: bool,
    /// The settings app's window icon must be replaced.
    pub app_icon: bool,
}

/// Textures for the previews, built when first shown.
#[derive(Default)]
pub struct IconSettings {
    app_tiles: HashMap<&'static str, Option<TextureHandle>>,
    #[cfg(windows)]
    mode_images: HashMap<&'static str, Option<TextureHandle>>,
    #[cfg(windows)]
    profile_icon: crate::profile_icon::ProfileIcon,
}

impl IconSettings {
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        opts: &mut Options,
        status: &mut Option<(String, bool)>,
    ) -> Changes {
        let mut changes = Changes::default();
        #[cfg(windows)]
        {
            self.mode_icon_ui(ui, opts, status, &mut changes);
            setting_divider(ui);
        }
        self.app_icon_ui(ui, opts, status, &mut changes);
        changes
    }

    #[cfg(windows)]
    fn mode_icon_ui(
        &mut self,
        ui: &mut egui::Ui,
        opts: &mut Options,
        status: &mut Option<(String, bool)>,
        changes: &mut Changes,
    ) {
        let label = |s: ModeIconStyle| match s {
            ModeIconStyle::Current => "文字だけ",
            ModeIconStyle::Badge => "四角",
            ModeIconStyle::Circle => "丸",
            ModeIconStyle::Custom => "画像",
        };
        setting_row(
            ui,
            "入力モードのアイコン",
            "タスクバーに出る「あ」「A」の見た目です。アプリを切り替えると反映されます。",
            |ui| {
                let before = opts.mode_icon_style;
                sweet_ui::dropdown(ui, "mode_icon_style", label(before)).show_ui(ui, |ui| {
                    for s in ModeIconStyle::ALL {
                        ui.selectable_value(&mut opts.mode_icon_style, s, label(s));
                    }
                });
                changes.options |= opts.mode_icon_style != before;
                ui.add_space(sweet_ui::metrics::S);
                for (icon, on) in [(IconFile::ModeOff, false), (IconFile::ModeOn, true)] {
                    let image = self.mode_image(ui.ctx(), icon);
                    mode_icon_preview(ui, opts.mode_icon_style, on, image.as_ref());
                }
            },
        );
        if opts.mode_icon_style != ModeIconStyle::Custom {
            return;
        }
        for (icon, title, desc) in [
            (
                IconFile::ModeOn,
                "「あ」の画像",
                "IME がオンの時の PNG 画像です。正方形がおすすめです。ないときは文字だけで表示します。",
            ),
            (
                IconFile::ModeOff,
                "「A」の画像",
                "IME がオフの時の PNG 画像です。正方形がおすすめです。ないときは文字だけで表示します。",
            ),
        ] {
            setting_divider(ui);
            setting_row(ui, title, desc, |ui| {
                self.image_buttons(ui, icon, status);
            });
        }
    }

    fn app_icon_ui(
        &mut self,
        ui: &mut egui::Ui,
        opts: &mut Options,
        status: &mut Option<(String, bool)>,
        changes: &mut Changes,
    ) {
        setting_row(
            ui,
            "設定アプリのアイコン",
            "この設定画面のタイトルバーとタスクバーに出るアイコンです。",
            |_| {},
        );
        ui.horizontal_wrapped(|ui| {
            for style in AppIconStyle::ALL {
                let name = match style {
                    AppIconStyle::Default => "いちご",
                    AppIconStyle::Mint => "ミント",
                    AppIconStyle::Soda => "ソーダ",
                    AppIconStyle::Lavender => "ラベンダー",
                    AppIconStyle::Mono => "モノクロ",
                    AppIconStyle::Custom => "画像",
                };
                let texture = self.app_tile(ui.ctx(), style);
                if app_tile(ui, texture.as_ref(), name, opts.app_icon_style == style).clicked()
                    && opts.app_icon_style != style
                {
                    opts.app_icon_style = style;
                    changes.options = true;
                    changes.app_icon = true;
                }
            }
        });
        if opts.app_icon_style == AppIconStyle::Custom {
            setting_divider(ui);
            setting_row(
                ui,
                "アイコンの画像",
                "PNG 画像です。正方形がおすすめです。ないときはいちごのアイコンを使います。",
                |ui| {
                    if self.image_buttons(ui, IconFile::App, status) {
                        changes.app_icon = true;
                    }
                },
            );
        }
        #[cfg(windows)]
        self.profile_icon_ui(ui, opts.app_icon_style, status);
    }

    /// Uses the app icon for Sweet IME in the language bar and the input
    /// switcher. That icon belongs to the machine, so it changes only on
    /// request and with administrator rights.
    #[cfg(windows)]
    fn profile_icon_ui(
        &mut self,
        ui: &mut egui::Ui,
        style: AppIconStyle,
        status: &mut Option<(String, bool)>,
    ) {
        if let Some(result) = self.profile_icon.poll() {
            *status = Some(match result {
                Ok(()) => (
                    "言語バーのアイコンを変更しました。反映されないアプリは、開き直すと変わります。"
                        .into(),
                    true,
                ),
                Err(e) => (e, false),
            });
        }
        if !crate::profile_icon::available() {
            return;
        }
        setting_divider(ui);
        setting_row(
            ui,
            "言語バーのアイコン",
            "言語バーと入力の切り替えに出る Sweet IME のアイコンを、上で選んだアイコンにします。管理者の許可が必要で、このパソコンのすべてのユーザーに反映されます。",
            |ui| {
                let busy = self.profile_icon.busy();
                if ui
                    .add_enabled(!busy, egui::Button::new("このアイコンにする"))
                    .clicked()
                {
                    let icon = (style != AppIconStyle::Default).then(|| app_icon(style));
                    self.profile_icon.apply(icon.as_ref(), ui.ctx());
                }
                if busy {
                    ui.spinner();
                }
            },
        );
    }

    /// "選ぶ…" and "削除" for one stored image. Returns whether it changed.
    fn image_buttons(
        &mut self,
        ui: &mut egui::Ui,
        icon: IconFile,
        status: &mut Option<(String, bool)>,
    ) -> bool {
        let exists = paths::icon_file(icon).is_some_and(|p| p.is_file());
        let mut changed = false;
        if exists && ui.button("削除").clicked() {
            *status = Some(match paths::remove_icon_file(icon) {
                Ok(()) => {
                    changed = true;
                    ("画像を削除しました。".into(), true)
                }
                Err(e) => (format!("画像を削除できませんでした: {e}"), false),
            });
        }
        if ui.button("画像を選ぶ…").clicked()
            && let Some(path) = pick_png("アイコンの画像を選ぶ")
        {
            *status = Some(
                match read_png(&path).and_then(|bytes| {
                    paths::save_icon_file(icon, &bytes).map_err(|e| e.to_string())
                }) {
                    Ok(()) => {
                        changed = true;
                        ("画像を保存しました。".into(), true)
                    }
                    Err(e) => (e, false),
                },
            );
        }
        if changed {
            // The text service notices the new file by its modification time.
            self.forget(icon);
        }
        changed
    }

    fn forget(&mut self, icon: IconFile) {
        match icon {
            IconFile::App => {
                self.app_tiles.remove(AppIconStyle::Custom.id());
            }
            #[cfg(windows)]
            IconFile::ModeOn | IconFile::ModeOff => {
                self.mode_images.remove(icon.file_name());
            }
            #[cfg(not(windows))]
            _ => {}
        }
    }

    /// The tile's picture: the icon, or `None` for a custom icon without an image.
    fn app_tile(&mut self, ctx: &egui::Context, style: AppIconStyle) -> Option<TextureHandle> {
        self.app_tiles
            .entry(style.id())
            .or_insert_with(|| {
                let icon = if style == AppIconStyle::Custom {
                    custom_app_icon()?
                } else {
                    app_icon(style)
                };
                let image = ColorImage::from_rgba_unmultiplied(
                    [icon.width as usize, icon.height as usize],
                    &icon.rgba,
                );
                Some(ctx.load_texture(
                    format!("app-icon-{}", style.id()),
                    image,
                    TextureOptions::LINEAR,
                ))
            })
            .clone()
    }

    #[cfg(windows)]
    fn mode_image(&mut self, ctx: &egui::Context, icon: IconFile) -> Option<TextureHandle> {
        self.mode_images
            .entry(icon.file_name())
            .or_insert_with(|| {
                let bytes = read_png(&paths::icon_file(icon)?).ok()?;
                let data = eframe::icon_data::from_png_bytes(&bytes).ok()?;
                let image = ColorImage::from_rgba_unmultiplied(
                    [data.width as usize, data.height as usize],
                    &data.rgba,
                );
                Some(ctx.load_texture(icon.file_name(), image, TextureOptions::LINEAR))
            })
            .clone()
    }
}

/// One choice of the app icon: the icon with its name under it, or a plus
/// sign for a custom icon that has no image yet.
fn app_tile(
    ui: &mut egui::Ui,
    texture: Option<&TextureHandle>,
    name: &str,
    selected: bool,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(vec2(84.0, 84.0), Sense::click());
    let visuals = ui.visuals();
    let outline = if selected {
        Stroke::new(2.0, visuals.selection.bg_fill)
    } else if response.hovered() {
        Stroke::new(1.0, visuals.widgets.hovered.bg_stroke.color)
    } else {
        Stroke::new(1.0, visuals.widgets.noninteractive.bg_stroke.color)
    };
    let painter = ui.painter_at(rect);
    painter.rect(
        rect,
        CornerRadius::same(RADIUS_CARD),
        visuals.extreme_bg_color,
        outline,
        StrokeKind::Inside,
    );
    let image = egui::Rect::from_center_size(rect.center() - vec2(0.0, 10.0), vec2(44.0, 44.0));
    match texture {
        Some(texture) => {
            painter.image(
                texture.id(),
                image,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        None => {
            painter.rect_stroke(
                image.shrink(2.0),
                CornerRadius::same(RADIUS_CARD),
                Stroke::new(1.0, visuals.weak_text_color()),
                StrokeKind::Inside,
            );
            painter.text(
                image.center(),
                egui::Align2::CENTER_CENTER,
                "+",
                egui::FontId::proportional(24.0),
                visuals.weak_text_color(),
            );
        }
    }
    painter.text(
        egui::pos2(rect.center().x, rect.bottom() - 14.0),
        egui::Align2::CENTER_CENTER,
        name,
        egui::FontId::proportional(12.5),
        visuals.text_color(),
    );
    response
}

/// A preview of the taskbar's mode icon, drawn like `langbar.rs` draws it.
#[cfg(windows)]
fn mode_icon_preview(
    ui: &mut egui::Ui,
    style: ModeIconStyle,
    on: bool,
    image: Option<&TextureHandle>,
) {
    let side = 28.0;
    let (rect, _) = ui.allocate_exact_size(vec2(side, side), Sense::hover());
    let painter = ui.painter_at(rect);
    if style == ModeIconStyle::Custom
        && let Some(texture) = image
    {
        let size = texture.resolution_vec2();
        let fit = size * (side / size.x.max(size.y));
        painter.image(
            texture.id(),
            egui::Rect::from_center_size(rect.center(), fit),
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            Color32::WHITE,
        );
        return;
    }
    let (r, g, b) = ModeIconStyle::shape_rgb(on);
    let fill = Color32::from_rgb(r, g, b);
    let (scale, color) = match style {
        ModeIconStyle::Badge => {
            painter.rect_filled(
                rect.shrink(0.5),
                CornerRadius::same((side * ModeIconStyle::BADGE_RADIUS) as u8),
                fill,
            );
            (ModeIconStyle::BADGE_GLYPH_SCALE, Color32::WHITE)
        }
        ModeIconStyle::Circle => {
            painter.circle_filled(rect.center(), side / 2.0 - 0.5, fill);
            (ModeIconStyle::CIRCLE_GLYPH_SCALE, Color32::WHITE)
        }
        ModeIconStyle::Current | ModeIconStyle::Custom => (0.9, ui.visuals().text_color()),
    };
    painter.text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        if on { "あ" } else { "A" },
        egui::FontId::proportional(side * scale),
        color,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_icon_is_the_bundled_one() {
        let base = sweet_ui::app_icon();
        let icon = app_icon(AppIconStyle::Default);
        assert_eq!((icon.width, icon.height), (base.width, base.height));
        assert_eq!(icon.rgba, base.rgba);
    }

    #[test]
    fn recolored_icons_keep_shape_and_whites() {
        let base = sweet_ui::app_icon();
        for style in [
            AppIconStyle::Mint,
            AppIconStyle::Soda,
            AppIconStyle::Lavender,
            AppIconStyle::Mono,
        ] {
            let icon = app_icon(style);
            assert_eq!((icon.width, icon.height), (base.width, base.height));
            assert_ne!(icon.rgba, base.rgba, "{style:?} changes the colours");
            for (a, b) in base
                .rgba
                .as_chunks::<4>()
                .0
                .iter()
                .zip(icon.rgba.as_chunks::<4>().0)
            {
                assert_eq!(a[3], b[3], "{style:?} keeps the alpha");
                if a[..3] == [255, 255, 255] {
                    assert_eq!(b[..3], [255, 255, 255], "{style:?} keeps white white");
                }
            }
        }
        let mono = app_icon(AppIconStyle::Mono);
        assert!(
            mono.rgba
                .as_chunks::<4>()
                .0
                .iter()
                .all(|p| p[0] == p[1] && p[1] == p[2])
        );
    }

    #[test]
    fn hsv_round_trips() {
        for rgb in [
            (1.0, 0.0, 0.0),
            (0.2, 0.6, 0.4),
            (0.9, 0.15, 0.44),
            (0.5, 0.5, 0.5),
        ] {
            let (h, s, v) = rgb_to_hsv(rgb.0, rgb.1, rgb.2);
            let back = hsv_to_rgb(h, s, v);
            for (x, y) in [(rgb.0, back.0), (rgb.1, back.1), (rgb.2, back.2)] {
                assert!((x - y).abs() < 1e-5, "{rgb:?} -> {back:?}");
            }
        }
    }

    #[test]
    fn read_png_rejects_files_that_are_not_usable_images() {
        let dir = std::env::temp_dir().join(format!("sweet-icon-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bad = dir.join("bad.png");
        std::fs::write(&bad, b"not a png").unwrap();
        assert!(read_png(&bad).is_err());
        let good = dir.join("good.png");
        std::fs::write(
            &good,
            include_bytes!("../../../assets/icon/sweet-ime-32.png"),
        )
        .unwrap();
        assert!(read_png(&good).is_ok());
        let big = dir.join("big.png");
        std::fs::write(&big, vec![0u8; MAX_ICON_BYTES as usize + 1]).unwrap();
        assert!(read_png(&big).unwrap_err().contains("2 MB"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
