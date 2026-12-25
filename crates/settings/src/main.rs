//! Sweet IME settings.
//!
//! Edits `config.txt`, `keymap.txt` and `romaji.tsv` (saved on every
//! change), manages the learning history and the user dictionary, and
//! downloads the optional neural model and updates.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod appearance;
mod apps_page;
mod context_stats;
#[cfg(windows)]
mod core_status;
mod dict_page;
#[cfg(not(target_os = "macos"))]
mod fcitx_theme;
#[cfg(not(target_os = "macos"))]
mod font_picker;
#[cfg(not(target_os = "macos"))]
mod icon_page;
mod keys_page;
mod learning_page;
mod lucide_icons;
mod markdown;
mod neural_page;
#[cfg(windows)]
mod profile_icon;
mod reports_page;
mod romaji_page;
mod server_autostart;
mod sidebar;
#[cfg(windows)]
mod single_instance;
mod system;
#[cfg(windows)]
mod taskbar_icon;
#[cfg(not(target_os = "macos"))]
mod theme_page;
mod update;
mod update_ui;
#[cfg(target_os = "linux")]
mod wayland_blur;
mod wheel;
#[cfg(windows)]
mod window_backdrop;

use eframe::egui::{self, RichText};
use neural_page::Download;
use sweet_engine::learning::Learned;
use sweet_engine::{Options, UserHistory, paths};
use sweet_ui::eframe;
use sweet_ui::{
    card, card_frame, card_group, section_header, setting_divider, setting_row, toggle,
};

/// GNOME leaves the title bar to winit, which draws the title with a single
/// system font that may lack Japanese glyphs.
#[cfg(target_os = "linux")]
const WINDOW_TITLE: &str = "Sweet IME";
#[cfg(not(target_os = "linux"))]
const WINDOW_TITLE: &str = "Sweet IME の設定";

fn main() -> eframe::Result<()> {
    #[cfg(windows)]
    {
        let args: Vec<String> = std::env::args().collect();
        if let Some(code) = profile_icon::run_elevated(&args) {
            std::process::exit(code);
        }
    }
    #[cfg(windows)]
    if std::env::args().any(|a| a == "--sign-in") {
        if let Err(error) = server_autostart::start_at_sign_in() {
            eprintln!("sweet-server: {error}");
        }
        return update_ui::check_at_sign_in();
    }
    #[cfg(not(target_os = "macos"))]
    if std::env::args().any(|a| a == "--check-update") {
        return update_ui::check_at_sign_in();
    }
    // Packaging: `--write-fcitx-themes <dir>` writes every fcitx5 theme.
    let args: Vec<String> = std::env::args().collect();
    #[cfg(not(target_os = "macos"))]
    if let Some(i) = args.iter().position(|a| a == "--write-fcitx-themes") {
        let Some(dir) = args.get(i + 1) else {
            eprintln!("usage: sweet-settings --write-fcitx-themes <dir>");
            std::process::exit(2);
        };
        if let Err(e) =
            fcitx_theme::write_themes(std::path::Path::new(dir), &fcitx_theme::all_themes())
        {
            eprintln!("cannot write the fcitx5 themes: {e}");
            std::process::exit(1);
        }
        return Ok(());
    }
    let requested = requested_page();
    let page = args
        .iter()
        .position(|a| a == "--page")
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
        .or(requested.as_deref())
        .map(|page| Page::from_arg(Some(page)));
    #[cfg(windows)]
    let Some(_instance) =
        single_instance::Instance::start(page).map_err(eframe::Error::AppCreation)?
    else {
        return Ok(());
    };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(WINDOW_TITLE)
            .with_icon(window_icon())
            // Matches sweet-settings.desktop (Wayland uses it to find the icon).
            .with_app_id("sweet-settings")
            .with_inner_size([820.0, 600.0])
            .with_min_inner_size([560.0, 400.0])
            // Windows draws its own acrylic backdrop, and Linux asks the
            // compositor for a transparent surface. macOS stays opaque.
            .with_transparent(cfg!(any(windows, target_os = "linux"))),
        ..Default::default()
    };
    eframe::run_native(
        "Sweet IME の設定",
        options,
        Box::new(move |cc| Ok(Box::new(App::new(cc, page.unwrap_or(Page::Input))?))),
    )
}

/// The window icon the user chose in the settings.
pub(crate) fn window_icon() -> egui::IconData {
    #[cfg(not(target_os = "macos"))]
    return icon_page::app_icon(paths::load_options().app_icon_style);
    #[cfg(target_os = "macos")]
    return sweet_ui::app_icon();
}

/// A settings page the IME asked this launch to open (taskbar menu). The
/// request is removed as it is read, so the next plain launch starts normally.
fn requested_page() -> Option<String> {
    let path = sweet_engine::paths::settings_page_file()?;
    let text = std::fs::read_to_string(&path).ok()?;
    let _ = std::fs::remove_file(&path);
    let page = text.trim().to_string();
    (!page.is_empty()).then_some(page)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Input,
    Keys,
    Romaji,
    Apps,
    #[cfg(not(target_os = "macos"))]
    Theme,
    Neural,
    Learning,
    Dictionary,
    About,
}

impl Page {
    #[cfg(windows)]
    const ALL: &[Page] = &[
        Page::Input,
        Page::Keys,
        Page::Romaji,
        Page::Apps,
        Page::Theme,
        Page::Neural,
        Page::Learning,
        Page::Dictionary,
        Page::About,
    ];
    /// Elsewhere the input method framework picks the program's mode, and
    /// the theme is written as an fcitx5 theme.
    #[cfg(not(any(windows, target_os = "macos")))]
    const ALL: &[Page] = &[
        Page::Input,
        Page::Keys,
        Page::Romaji,
        Page::Theme,
        Page::Neural,
        Page::Learning,
        Page::Dictionary,
        Page::About,
    ];
    #[cfg(target_os = "macos")]
    const ALL: &[Page] = &[
        Page::Input,
        Page::Keys,
        Page::Romaji,
        Page::Neural,
        Page::Learning,
        Page::Dictionary,
        Page::About,
    ];

    fn from_arg(page: Option<&str>) -> Self {
        match page {
            Some("neural") => Self::Neural,
            Some("keys") => Self::Keys,
            Some("romaji") => Self::Romaji,
            Some("apps") => Self::Apps,
            #[cfg(not(target_os = "macos"))]
            Some("theme") => Self::Theme,
            Some("learning") => Self::Learning,
            Some("dictionary") => Self::Dictionary,
            Some("about") => Self::About,
            _ => Self::Input,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Page::Input => "入力",
            Page::Keys => "キー",
            Page::Romaji => "ローマ字",
            Page::Apps => "アプリ",
            #[cfg(not(target_os = "macos"))]
            Page::Theme => "テーマ",
            Page::Neural => "AI 変換",
            Page::Learning => "学習",
            Page::Dictionary => "辞書",
            Page::About => "情報",
        }
    }

    fn icon(self) -> appearance::NavIcon {
        match self {
            Page::Input => appearance::NavIcon::Input,
            Page::Keys => appearance::NavIcon::Keys,
            Page::Romaji => appearance::NavIcon::Romaji,
            Page::Apps => appearance::NavIcon::Apps,
            #[cfg(not(target_os = "macos"))]
            Page::Theme => appearance::NavIcon::Theme,
            Page::Neural => appearance::NavIcon::Neural,
            Page::Learning => appearance::NavIcon::Learning,
            Page::Dictionary => appearance::NavIcon::Dictionary,
            Page::About => appearance::NavIcon::About,
        }
    }
}

struct App {
    page: Page,
    #[cfg(windows)]
    activation: single_instance::Activation,
    #[cfg(windows)]
    backdrop: window_backdrop::WindowBackdrop,
    #[cfg(windows)]
    taskbar_icon: taskbar_icon::TaskbarIcon,
    #[cfg(target_os = "linux")]
    wayland_blur: wayland_blur::WindowBlur,
    clear_color: [f32; 4],
    opts: Options,
    user_theme: sweet_engine::UserTheme,
    #[cfg(not(target_os = "macos"))]
    saved_user_themes: Vec<sweet_engine::theme::SavedUserTheme>,
    #[cfg(not(target_os = "macos"))]
    saved_user_themes_error: Option<String>,
    #[cfg(not(target_os = "macos"))]
    user_theme_name: String,
    /// Path typed into the theme file card.
    #[cfg(not(target_os = "macos"))]
    theme_file: String,
    /// Result of the last export or import, shown under the card's buttons.
    #[cfg(not(target_os = "macos"))]
    theme_file_message: Option<(String, bool)>,
    /// Whether the export and import include the look (shape and user theme).
    #[cfg(not(target_os = "macos"))]
    theme_file_appearance: bool,
    /// Whether the export and import include the saved presets.
    #[cfg(not(target_os = "macos"))]
    theme_file_presets: bool,
    #[cfg(not(target_os = "macos"))]
    font_picker: Option<font_picker::FontPicker>,
    #[cfg(not(target_os = "macos"))]
    icons: icon_page::IconSettings,
    status: Option<(String, bool)>,
    history: Option<UserHistory>,
    learned: Vec<(String, Learned)>,
    /// Computed with `learned`, not every frame.
    learning_stats: Option<learning_page::LearningStats>,
    filter: String,
    /// Whether the settings window had keyboard focus on the last frame.
    focused: bool,
    confirm_clear: bool,
    download: Option<Download>,
    import_model_path: String,
    /// Native path of a dropped model file (kept for non-UTF-8 names).
    import_model_source: Option<std::path::PathBuf>,
    keys: keys_page::KeysPage,
    romaji: romaji_page::RomajiPage,
    apps: apps_page::AppsPage,
    dict: dict_page::DictPage,
    reports: reports_page::ReportsSection,
    updater: update::Updater,
    server_autostart: server_autostart::ServerAutostart,
    #[cfg(windows)]
    core_status: core_status::CoreStatus,
    /// The sidebar shows only icons.
    compact_nav: bool,
    wheel: wheel::WheelEase,
    #[cfg(not(any(windows, target_os = "macos")))]
    notify_debug: update_ui::NotifyDebug,
}

impl App {
    fn new(
        cc: &eframe::CreationContext<'_>,
        page: Page,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        sweet_ui::setup(&cc.egui_ctx);
        appearance::install_icon_font(&cc.egui_ctx);
        cc.egui_ctx.options_mut(|o| {
            o.input_options.line_scroll_speed = appearance::wheel_scroll_points();
        });
        paths::unprotect_user_files();
        #[cfg(windows)]
        if let Err(error) = paths::sync_app_container_settings() {
            eprintln!("AppContainer settings: {error}");
        }
        let history = paths::user_history();
        let opts = paths::load_options();
        let user_theme = paths::load_user_theme();
        #[cfg(not(target_os = "macos"))]
        let (saved_user_themes, saved_user_themes_error) = match paths::load_saved_user_themes() {
            Ok(list) => (list, None),
            Err(e) => (Vec::new(), Some(e.to_string())),
        };
        let updater = {
            let mut updater = update::Updater::new();
            if opts.update_check {
                updater.check(&cc.egui_ctx);
            }
            updater
        };
        let sys_light = cc.egui_ctx.system_theme() == Some(egui::Theme::Light);
        let init_colors = if opts.theme == sweet_engine::Theme::Custom {
            user_theme.colors()
        } else {
            opts.theme.colors(sys_light)
        };
        #[cfg(windows)]
        let mut backdrop = window_backdrop::WindowBackdrop::new(cc);
        #[cfg(windows)]
        let translucent = backdrop.sync(
            appearance::desired_backdrop(opts.theme, &user_theme),
            init_colors.dark,
            init_colors.bg,
            init_colors.border,
        ) != appearance::BackdropMode::Opaque;
        #[cfg(target_os = "linux")]
        let translucent = appearance::window_translucent(opts.theme, &user_theme);
        #[cfg(not(any(windows, target_os = "linux")))]
        let translucent = false;
        let clear_color = if translucent {
            [0.0; 4]
        } else {
            egui::Color32::from_rgb(init_colors.bg.0, init_colors.bg.1, init_colors.bg.2)
                .to_normalized_gamma_f32()
        };
        let mut app = Self {
            page,
            #[cfg(windows)]
            activation: single_instance::Activation::register(cc)?,
            #[cfg(windows)]
            backdrop,
            #[cfg(windows)]
            taskbar_icon: taskbar_icon::TaskbarIcon::new(cc, &icon_page::app_icon(opts.app_icon_style)),
            #[cfg(target_os = "linux")]
            wayland_blur: wayland_blur::WindowBlur::default(),
            clear_color,
            opts,
            user_theme,
            #[cfg(not(target_os = "macos"))]
            saved_user_themes,
            #[cfg(not(target_os = "macos"))]
            saved_user_themes_error,
            #[cfg(not(target_os = "macos"))]
            user_theme_name: String::new(),
            #[cfg(not(target_os = "macos"))]
            theme_file: default_theme_file(),
            #[cfg(not(target_os = "macos"))]
            theme_file_message: None,
            #[cfg(not(target_os = "macos"))]
            theme_file_appearance: true,
            #[cfg(not(target_os = "macos"))]
            theme_file_presets: true,
            #[cfg(not(target_os = "macos"))]
            // Start listing the installed fonts before the page opens.
            font_picker: Some(font_picker::FontPicker::new()),
            #[cfg(not(target_os = "macos"))]
            icons: icon_page::IconSettings::default(),
            status: None,
            history,
            learned: Vec::new(),
            learning_stats: None,
            filter: String::new(),
            focused: false,
            confirm_clear: false,
            download: None,
            import_model_path: String::new(),
            import_model_source: None,
            keys: keys_page::KeysPage::new(),
            romaji: romaji_page::RomajiPage::new(),
            apps: apps_page::AppsPage::new(),
            dict: dict_page::DictPage::new(),
            reports: reports_page::ReportsSection::new(),
            updater,
            server_autostart: Default::default(),
            #[cfg(windows)]
            core_status: Default::default(),
            compact_nav: sidebar::load_compact(),
            wheel: wheel::WheelEase::default(),
            #[cfg(not(any(windows, target_os = "macos")))]
            notify_debug: Default::default(),
        };
        app.reload_history();
        Ok(app)
    }

    fn reload_history(&mut self) {
        if let Some(h) = &mut self.history {
            self.learned = h.all();
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_millis() as u64);
            self.learning_stats = (!self.learned.is_empty())
                .then(|| learning_page::LearningStats::new(&self.learned, now));
        }
    }

    fn select_page(&mut self, page: Page) {
        self.page = page;
        if page == Page::Learning {
            self.reload_history();
        }
    }

    fn save(&mut self) {
        self.status = Some(match paths::save_options(&self.opts) {
            Ok(()) => (
                "保存しました。アプリを切り替えると反映されます。".into(),
                true,
            ),
            Err(e) => (format!("保存できませんでした: {e}"), false),
        });
    }

    fn reload_options(&mut self) {
        let Some(path) = paths::config_file() else {
            return;
        };
        match paths::read_options(&path) {
            Ok(opts) => self.opts = opts,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                self.status = Some((format!("設定を読み込めませんでした: {e}"), false));
            }
        }
    }
}

/// Opens a folder in the file manager.
fn open_folder(dir: &std::path::Path) {
    if !dir.is_dir() {
        return;
    }
    #[cfg(windows)]
    let mut cmd = std::process::Command::new(crate::system::windows_dir_exe("explorer.exe"));
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = std::process::Command::new("/usr/bin/open");
        c.arg("--");
        c
    };
    #[cfg(not(any(windows, target_os = "macos")))]
    let mut cmd = crate::system::command("xdg-open");
    if let Ok(child) = cmd
        .arg(dir)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
    {
        #[cfg(not(windows))]
        std::thread::spawn(move || {
            let mut child = child;
            let _ = child.wait();
        });
        #[cfg(windows)]
        drop(child);
    }
}

impl eframe::App for App {
    fn raw_input_hook(&mut self, ctx: &egui::Context, raw_input: &mut egui::RawInput) {
        self.wheel.process(ctx, raw_input);
    }

    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        self.clear_color
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        // Another process (the IME's taskbar menu) can change the options
        // while this window is open. Take the file when the window is focused.
        let focused = ui.input(|i| i.viewport().focused).unwrap_or(false);
        if focused && !self.focused {
            self.reload_options();
            // macOS activates a running Settings app without new arguments,
            // so the input menu leaves its page request in a file.
            #[cfg(target_os = "macos")]
            if let Some(page) = requested_page() {
                self.select_page(Page::from_arg(Some(&page)));
            }
        }
        self.focused = focused;
        #[cfg(windows)]
        if self.activation.take_activation() {
            // The IME's taskbar menu can change options (private mode) while
            // this window is open; the file is the truth before the next save.
            self.reload_options();
        }
        #[cfg(windows)]
        if let Some(page) = self.activation.take_page() {
            self.select_page(page);
        }
        if self.wheel.pending() {
            ui.ctx().request_repaint();
        }
        self.updater.poll(ui.ctx());
        #[cfg(windows)]
        if matches!(self.updater.state, update::State::Launched) {
            // Let the installer replace this program.
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
        }
        self.poll_download(ui.ctx());

        #[cfg(windows)]
        let active_backdrop = {
            let desired = appearance::desired_backdrop(self.opts.theme, &self.user_theme);
            let colors = if self.opts.theme == sweet_engine::Theme::Custom {
                self.user_theme.colors()
            } else {
                self.opts.theme.colors(appearance::system_light(ui))
            };
            self.backdrop
                .sync(desired, colors.dark, colors.bg, colors.border)
        };
        #[cfg(target_os = "linux")]
        let active_backdrop = {
            let translucent = appearance::window_translucent(self.opts.theme, &self.user_theme);
            self.wayland_blur.sync(_frame, translucent);
            if translucent {
                appearance::BackdropMode::PlainTransparent
            } else {
                appearance::BackdropMode::Opaque
            }
        };
        #[cfg(not(any(windows, target_os = "linux")))]
        let active_backdrop = appearance::BackdropMode::Opaque;

        let theme =
            appearance::apply_with_backdrop(ui, self.opts.theme, &self.user_theme, active_backdrop);
        self.clear_color = theme.clear_color;
        // Animate the app's own controls only when the candidate window fades.
        ui.style_mut().animation_time = if self.opts.window_fade {
            self.opts.animation_speed.seconds()
        } else {
            0.0
        };
        let nav_frame = egui::Frame::new()
            .fill(theme.sidebar_fill)
            .inner_margin(sweet_ui::margin(sweet_ui::metrics::M, sweet_ui::metrics::L));
        // The sidebar narrows to its icon column, and widens back, over the
        // app's animation time.
        let compact = ui.ctx().animate_bool_with_time(
            egui::Id::unique("nav_compact"),
            self.compact_nav,
            ui.style().animation_time,
        );
        let nav_width = egui::lerp(NAV_WIDTH..=NAV_COMPACT_WIDTH, compact);
        let nav_resp = egui::Panel::left("nav")
            .resizable(false)
            .exact_size(nav_width)
            .frame(nav_frame)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("nav_scroll")
                    .auto_shrink(false)
                    .show(ui, |ui| {
                        // The button and the app's name share one row, so the
                        // pages stay where they are when the name hides. The
                        // 情報 page shows the version.
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            let toggle = theme.navigation_toggle(ui, compact);
                            if toggle.clicked() {
                                self.compact_nav = !self.compact_nav;
                                if let Err(e) = sidebar::save_compact(self.compact_nav) {
                                    self.status = Some((
                                        format!("サイドバーの状態を保存できませんでした: {e}"),
                                        false,
                                    ));
                                }
                            }
                            if compact < 1.0 {
                                nav_title(ui, toggle.rect.height(), 1.0 - compact);
                            }
                        });
                        ui.add_space(sweet_ui::metrics::M);
                        ui.spacing_mut().item_spacing.y = 3.0;
                        let mut active_indicator = None;
                        for &p in Page::ALL {
                            #[cfg(not(target_os = "macos"))]
                            let split_before = matches!(p, Page::Theme | Page::About);
                            #[cfg(target_os = "macos")]
                            let split_before = matches!(p, Page::Neural | Page::About);
                            if split_before {
                                ui.add_space(sweet_ui::metrics::S);
                                setting_divider(ui);
                                ui.add_space(sweet_ui::metrics::S);
                            }
                            let selected = self.page == p;
                            let item =
                                theme.navigation_item(ui, p.icon(), p.label(), selected, compact);
                            if selected {
                                active_indicator = Some((item.rect.left(), item.rect.center().y));
                            }
                            if item.clicked() {
                                self.select_page(p);
                            }
                        }
                        if let Some((left_x, center_y)) = active_indicator {
                            theme.paint_nav_indicator(ui, left_x, center_y);
                        }
                    });
            });

        let content_frame = egui::Frame::new()
            .fill(theme.panel_fill)
            .inner_margin(egui::Margin {
                left: sweet_ui::metrics::XL as i8,
                right: SCROLL_GAP as i8,
                top: sweet_ui::metrics::L as i8,
                bottom: sweet_ui::metrics::L as i8,
            });
        egui::CentralPanel::default()
            .frame(content_frame)
            .show(ui, |ui| {
                // As much room between the page and the scroll bar as between the
                // scroll bar and the window edge.
                let bar_inner_margin = ui.spacing().scroll.bar_inner_margin;
                ui.spacing_mut().scroll.bar_inner_margin = SCROLL_GAP;
                let bar_width = ui.spacing().scroll.allocated_width();
                let outer_width = ui.available_width();
                // One scroll state per page, so a page never starts out with
                // another page's scroll bar.
                let scroll = egui::ScrollArea::vertical()
                    .id_salt(("page_scroll", self.page.label()))
                    .auto_shrink(false)
                    .show(ui, |ui| {
                        ui.spacing_mut().scroll.bar_inner_margin = bar_inner_margin;
                        // Always leave the scroll bar's room, so the page keeps its
                        // width while egui slides the bar in and on pages that fit.
                        centered_column(ui, outer_width - bar_width, MAX_PAGE_WIDTH, |ui| {
                            ui.horizontal(|ui| {
                                sweet_ui::title(ui, self.page.label());
                                if self.opts.private_mode {
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            sweet_ui::private_status_pill(ui);
                                        },
                                    );
                                }
                            });
                            ui.add_space(4.0);
                            if self.page != Page::About {
                                update_ui::banner(ui, &mut self.updater);
                            }
                            match self.page {
                                Page::Input => self.input_page(ui),
                                Page::Keys => self.keys.ui(ui, &mut self.status),
                                Page::Romaji => self.romaji.ui(ui, &mut self.status),
                                Page::Apps => self.apps.ui(ui, &mut self.status),
                                #[cfg(not(target_os = "macos"))]
                                Page::Theme => self.theme_page(ui),
                                Page::Neural => self.neural_page(ui),
                                Page::Learning => self.learning_page(ui),
                                Page::Dictionary => {
                                    self.dict.ui(ui, &mut self.status, self.opts.private_mode)
                                }
                                Page::About => self.about_page(ui),
                            }
                            if let Some((msg, ok)) = &self.status {
                                ui.add_space(8.0);
                                let color = if *ok {
                                    ui.visuals().weak_text_color()
                                } else {
                                    ui.visuals().error_fg_color
                                };
                                ui.label(RichText::new(msg).small().color(color));
                            }
                        });
                    });
                close_popups_on_scroll(ui.ctx(), scroll.id, scroll.state.clamped_offset());
                // egui slides the scroll bar in when a scroll area first finds
                // its content too tall. On a page's first frame, show the bar as
                // it ends up, and draw the frame again with it.
                let shown = scroll.id.with("sweet_shown");
                if !ui
                    .ctx()
                    .data(|d| d.get_temp::<bool>(shown).unwrap_or(false))
                {
                    ui.ctx().data_mut(|d| d.insert_temp(shown, true));
                    let overflows = scroll.content_size.y > scroll.inner_rect.height();
                    ui.ctx()
                        .animate_bool_with_time(scroll.id.with("v"), overflows, 0.0);
                    if overflows {
                        ui.ctx().request_discard("page scroll bar shown");
                    }
                }
            });
        let nav_rect = nav_resp.response.rect;
        ui.painter().vline(
            nav_rect.right(),
            nav_rect.top()..=nav_rect.bottom(),
            egui::Stroke::new(1.0, theme.hairline),
        );
    }
}

/// Gap on each side of the page's scroll bar.
const SCROLL_GAP: f32 = sweet_ui::metrics::M;
/// How far the sidebar title sits above the row's center. A Latin title's
/// line box leaves room below the capitals, so centering the box puts the
/// letters lower than the menu button's lines.
const NAV_TITLE_LIFT: f32 = 1.5;

/// The app's name beside the sidebar button, level with its lines. It fades
/// with `shown` and is cut off at the sidebar's edge while the sidebar narrows.
fn nav_title(ui: &mut egui::Ui, height: f32, shown: f32) {
    let color = ui.visuals().strong_text_color().gamma_multiply(shown);
    let galley = ui.painter().layout_no_wrap(
        "Sweet IME".to_owned(),
        egui::FontId::proportional(18.5),
        color,
    );
    let size = egui::vec2(ui.available_width().max(0.0), height);
    let (rect, response) = ui.allocate_exact_size(size, egui::Sense::hover());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Label, true, "Sweet IME"));
    let top = rect.center().y - galley.size().y / 2.0 - NAV_TITLE_LIFT;
    ui.painter()
        .with_clip_rect(rect.intersect(ui.clip_rect()))
        .galley(egui::pos2(rect.left(), top), galley, color);
}

/// The sidebar's width with labels.
const NAV_WIDTH: f32 = 180.0;
/// The sidebar's width with icons only: the icon column and the frame's margins.
const NAV_COMPACT_WIDTH: f32 = appearance::NAV_ICON_COLUMN + 2.0 * sweet_ui::metrics::M;
/// Pages wider than this look sparse in a maximized window.
const MAX_PAGE_WIDTH: f32 = 920.0;

/// Lays out `add_contents` in a column at most `max_width` wide, centered in
/// the first `width` of the available space.
fn centered_column(
    ui: &mut egui::Ui,
    width: f32,
    max_width: f32,
    add_contents: impl FnOnce(&mut egui::Ui),
) {
    let mut available = ui.available_rect_before_wrap();
    available.max.x = available.min.x + width;
    let width = available.width().min(max_width);
    let rect = egui::Rect::from_min_size(
        egui::pos2(available.center().x - width / 2.0, available.top()),
        egui::vec2(width, available.height()),
    );
    let mut column = ui.new_child(egui::UiBuilder::new().max_rect(rect));
    column.set_width(width);
    add_contents(&mut column);
    // Report the column's width, not what its contents took: a vertical
    // scroll area grows to fit wider content, which would push its scroll
    // bar toward the window edge when a row does not quite fit.
    let used = egui::Rect::from_min_size(rect.min, egui::vec2(width, column.min_rect().height()));
    ui.advance_cursor_after_rect(used);
}

impl App {
    fn input_page(&mut self, ui: &mut egui::Ui) {
        let mut changed = false;

        section_header(ui, "変換");
        card_group(ui, |ui| {
            setting_row(
                ui,
                "ライブ変換",
                "入力しながら漢字に変換して表示します。Enter で確定、Esc で読みに戻ります。",
                |ui| {
                    changed |= toggle(ui, &mut self.opts.live_conversion).changed();
                },
            );
            setting_divider(ui);
            setting_row(
                ui,
                "句読点や括弧で自動確定",
                "入力中に選んだ句読点や括弧を打つと、直前の変換を自動確定して記号を続けて入力します。",
                |ui| {
                    changed |= toggle(ui, &mut self.opts.auto_commit_punctuation).changed();
                },
            );
            if self.opts.auto_commit_punctuation {
                setting_divider(ui);
                egui::Frame::new()
                    .inner_margin(sweet_ui::margin(sweet_ui::metrics::M, sweet_ui::metrics::M))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.spacing_mut().item_spacing.y = sweet_ui::metrics::XS;
                        ui.label(RichText::new("自動確定する記号").size(15.5));
                        ui.label(
                            RichText::new(
                                "チェックした記号を入力したときに自動確定します。句読点スタイルや半角記号の設定に合わせて判定します。",
                            )
                            .small()
                            .weak(),
                        );
                        ui.add_space(sweet_ui::metrics::S);
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = sweet_ui::metrics::M;
                            ui.spacing_mut().item_spacing.y = sweet_ui::metrics::S;
                            for symbol in sweet_engine::AutoCommitSymbol::ALL {
                                let mut on = self.opts.auto_commit_symbols.contains(symbol);
                                if sweet_ui::checkbox(ui, &mut on, symbol.label()).changed() {
                                    self.opts.auto_commit_symbols.set(symbol, on);
                                    changed = true;
                                }
                            }
                        });
                    });
            }
            setting_divider(ui);
            setting_row(
                ui,
                "予測変換",
                "入力中に続きの候補を表示します。Tab キーで選択できます。",
                |ui| {
                    changed |= toggle(ui, &mut self.opts.suggestions).changed();
                },
            );
            setting_divider(ui);
            setting_row(
                ui,
                "常に予測変換を表示する",
                "1 文字目の入力中や続きの候補が少ないときも、予測変換ウィンドウを常に表示します。",
                |ui| {
                    ui.add_enabled_ui(self.opts.suggestions, |ui| {
                        changed |= toggle(ui, &mut self.opts.always_show_suggestions).changed();
                    });
                },
            );
        });

        section_header(ui, "文字の入力");
        card_group(ui, |ui| {
            setting_row(
                ui,
                "常に半角スペースを入力",
                "空白を入力するときに半角にします。読みの入力中は Space で変換します。",
                |ui| {
                    changed |= toggle(ui, &mut self.opts.halfwidth_space).changed();
                },
            );
            setting_divider(ui);
            setting_row(
                ui,
                "常に記号を半角で入力",
                "（）、！、？、＠ などの記号を半角で入力します。変換すると全角候補も選べます。",
                |ui| {
                    changed |= toggle(ui, &mut self.opts.halfwidth_symbols).changed();
                },
            );
            setting_divider(ui);
            setting_row(
                ui,
                "テンキーは直接入力",
                "読みを入力していないとき、テンキーの数字と記号を半角のままアプリに入力します。読みの入力中は読みに加わります。",
                |ui| {
                    changed |= toggle(ui, &mut self.opts.numpad_direct).changed();
                },
            );
            setting_divider(ui);
            setting_row(
                ui,
                "文字種変換キーで段階的に変換",
                "F6〜F10 を続けて押すと、MS-IME のように一部ずつ変換します。F6 は先頭から 1 文字ずつカタカナ、F7 / F8 は末尾から 1 文字ずつひらがな、F9 / F10 は小文字 → 大文字 → 先頭だけ大文字です。",
                |ui| {
                    changed |= toggle(ui, &mut self.opts.stepwise_transliteration).changed();
                },
            );
            setting_divider(ui);
            setting_row(
                ui,
                "句読点",
                "「,」と「.」で入力する句読点です。数字の間では小数点と桁区切りになります。",
                |ui| {
                    let options = sweet_engine::PunctuationStyle::ALL.map(|s| (s, s.label()));
                    changed |= sweet_ui::segmented(ui, &mut self.opts.punctuation_style, &options)
                        .changed();
                },
            );
            setting_divider(ui);
            setting_row(
                ui,
                "英単語の判定",
                "文の途中でもローマ字にならない英単語を変換します（例: softwarewo → softwareを）。F10 で直した単語も覚えます。",
                |ui| {
                    changed |= toggle(ui, &mut self.opts.english_words).changed();
                },
            );
            setting_divider(ui);
            setting_row(
                ui,
                "Shift の英字入力を 1 単語で戻す",
                "Shift で始めた英字のあとにローマ字が続くと自動で日本語入力に戻します（例: Googlehakensaku → Google検索）。",
                |ui| {
                    changed |= toggle(ui, &mut self.opts.shift_one_word).changed();
                },
            );
            setting_divider(ui);
            setting_row(
                ui,
                "英単語をカタカナで出す",
                "「best」→「ベスト」のようにカタカナ語を先に出します（英字は次の候補）。",
                |ui| {
                    changed |= toggle(ui, &mut self.opts.english_katakana).changed();
                },
            );
        });

        section_header(ui, "候補に加えるもの");
        card_group(ui, |ui| {
            setting_row(
                ui,
                "日付と時刻",
                "「きょう」「あした」で日付、「いま」で時刻を候補に出します。",
                |ui| {
                    changed |= toggle(ui, &mut self.opts.dates).changed();
                },
            );
            setting_divider(ui);
            setting_row(
                ui,
                "絵文字と顔文字",
                "「えがお」「ねこ」や「:smile:」で絵文字、「かお」で顔文字を候補に出します。",
                |ui| {
                    changed |= toggle(ui, &mut self.opts.emoji).changed();
                },
            );
            setting_divider(ui);
            setting_row(
                ui,
                "計算",
                "「1+2*3=」のように = で終わる式を打つと答えを候補に出します。",
                |ui| {
                    changed |= toggle(ui, &mut self.opts.calculator).changed();
                },
            );
            setting_divider(ui);
            setting_row(
                ui,
                "Google クラウド変換",
                "スペース変換時にひと文節のかなを Google（Google CGI API for Japanese Input）へ送信し、変換候補を候補の最後に追加します。パスワード欄やプライベートモードでは送信しません。",
                |ui| {
                    changed |= toggle(ui, &mut self.opts.google_cloud).changed();
                },
            );
            setting_divider(ui);
            setting_row(
                ui,
                "Simeji クラウド変換",
                "スペース変換時にひと文節のかなを Simeji へ送信し、顔文字を候補に追加します。",
                |ui| {
                    changed |= toggle(ui, &mut self.opts.simeji_cloud).changed();
                },
            );
        });

        #[cfg(any(windows, target_os = "linux"))]
        {
            section_header(ui, "表示と操作");
            card_group(ui, |ui| {
                setting_row(
                    ui,
                    "入力した文字を表示",
                    "変換中の文字の近くに、打ったローマ字（konnnitiha）やひらがな読み（こんにちは）を表示します。",
                    |ui| {
                        changed |= toggle(ui, &mut self.opts.show_typed_input).changed();
                    },
                );
                if self.opts.show_typed_input {
                    setting_divider(ui);
                    setting_row(
                        ui,
                        "表示する文字",
                        "ひらがな読みにすると、Backspace で消える単位がそのまま分かります。",
                        |ui| {
                            let options =
                                sweet_engine::TypedInputStyle::ALL.map(|s| (s, s.label()));
                            changed |=
                                sweet_ui::segmented(ui, &mut self.opts.typed_input_style, &options)
                                    .changed();
                        },
                    );
                }
                setting_divider(ui);
                setting_row(
                    ui,
                    "確定の取り消し",
                    "確定した直後に Ctrl+Backspace を押すと、確定前の読みに戻します。",
                    |ui| {
                        changed |= toggle(ui, &mut self.opts.undo_commit).changed();
                    },
                );
                setting_divider(ui);
                setting_row(
                    ui,
                    "入力モードを表示",
                    if cfg!(windows) {
                        "IME のオン/オフを切り替えたとき、文字カーソルの近くに「あ」「A」を表示します。"
                    } else {
                        "IME のオン/オフを切り替えたとき、入力位置の近くに「あ」「A」のポップアップを表示します。"
                    },
                    |ui| {
                        changed |= toggle(ui, &mut self.opts.mode_indicator).changed();
                    },
                );
            });
        }

        if changed {
            self.save();
        }
    }
}

/// Creates the diagnostic log folder and lets app containers (UWP apps such
/// as Sticky Notes) write to it. They cannot reach the rest of the data
/// folder, and the files they create there inherit this permission.
#[cfg(windows)]
fn prepare_debug_dir(dir: &std::path::Path) -> std::io::Result<()> {
    if matches!(std::fs::symlink_metadata(dir), Ok(m) if m.file_type().is_symlink()) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "diagnostic log folder must not be a symlink",
        ));
    }
    std::fs::create_dir_all(dir)?;
    let meta = std::fs::symlink_metadata(dir)?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "diagnostic log folder is not a regular directory",
        ));
    }
    // S-1-15-2-1 is ALL APPLICATION PACKAGES; W grants write and append but
    // not delete, so an app container cannot rewrite or remove the log.
    // Opening a file also needs read-attributes (which CreateFileW always
    // asks for) and read-control (part of the generic write access an append
    // asks for); without them the switch file looks absent and the log
    // cannot be opened. Read-data stays denied, so the log is not readable.
    let icacls = crate::system::windows_system_exe("icacls.exe");
    let status = crate::system::hidden_command(icacls)
        .arg(dir)
        .args(["/grant", "*S-1-15-2-1:(OI)(CI)(W,RA,RC)", "/L", "/Q"])
        .status()?;
    if status.success() {
        Ok(())
    } else {
        Err(std::io::Error::other(format!("icacls failed: {status}")))
    }
}

/// The switch for the text service's diagnostic log, which records where
/// the candidate window is placed in each app (never the typed text).
#[cfg(windows)]
fn diagnostic_log_card(ui: &mut egui::Ui, status: &mut Option<(String, bool)>) {
    let Some(dir) = paths::tsf_debug_dir() else {
        return;
    };
    let flag = dir.join(paths::TSF_DEBUG_FLAG);
    let log = dir.join(paths::TSF_DEBUG_LOG);
    let mut on = flag.exists();
    card(
        ui,
        "診断ログ",
        "候補欄が出ないなどの不具合を調べるために、候補欄の位置を決めた経過を記録します。入力した文字やキーは記録しません。",
        |ui| {
            if toggle(ui, &mut on).changed() {
                let result = if on {
                    prepare_debug_dir(&dir).and_then(|_| std::fs::write(&flag, b""))
                } else {
                    std::fs::remove_file(&flag)
                };
                if let Err(e) = result {
                    *status = Some((format!("診断ログを設定できませんでした: {e}"), false));
                }
            }
        },
    );
    if log.exists() {
        ui.horizontal(|ui| {
            ui.label(RichText::new(log.to_string_lossy()).small().weak());
            if ui.button("フォルダーを開く").clicked() {
                open_folder(&dir);
            }
        });
    }
}

#[cfg(not(target_os = "macos"))]
fn commit_slider(resp: &egui::Response) -> bool {
    resp.drag_stopped() || (resp.changed() && !resp.dragged())
}

#[cfg(not(target_os = "macos"))]
fn fixed_point_slider(
    ui: &mut egui::Ui,
    raw: &mut u16,
    scale: f32,
    range: std::ops::RangeInclusive<f32>,
    step: f64,
    suffix: &str,
) -> bool {
    let mut value = *raw as f32 / scale;
    let resp = sweet_ui::slider(
        ui,
        egui::Slider::new(&mut value, range)
            .step_by(step)
            .suffix(suffix),
    );
    if resp.changed() {
        *raw = (value * scale).round() as u16;
    }
    commit_slider(&resp)
}

impl App {
    #[cfg(not(target_os = "macos"))]
    fn theme_page(&mut self, ui: &mut egui::Ui) {
        section_header(ui, "候補ウィンドウの表示");
        let mut display_changed = false;
        card_group(ui, |ui| {
            self.font_picker
                .get_or_insert_with(font_picker::FontPicker::new)
                .ui(ui, &mut self.status);
            setting_divider(ui);
            setting_row(
                ui,
                "ウィンドウのフェード",
                "候補ウィンドウが表示される時と消える時にフェードアニメーションを行います。",
                |ui| {
                    display_changed |= toggle(ui, &mut self.opts.window_fade).changed();
                },
            );
            if self.opts.window_fade {
                setting_divider(ui);
                setting_row(
                    ui,
                    "アニメーションの速度",
                    "この設定画面でボタンなどが動く速さを選びます。",
                    |ui| {
                        use sweet_engine::AnimationSpeed;
                        let options = AnimationSpeed::ALL.map(|s| {
                            let label = match s {
                                AnimationSpeed::Fast => "速い",
                                AnimationSpeed::Normal => "標準",
                                AnimationSpeed::Slow => "ゆっくり",
                            };
                            (s, label)
                        });
                        display_changed |=
                            sweet_ui::segmented(ui, &mut self.opts.animation_speed, &options)
                                .changed();
                    },
                );
            }
            setting_divider(ui);
            setting_row(
                ui,
                "ゲーミングモード",
                "候補ウィンドウの縁を流れる虹色で光らせます。",
                |ui| {
                    display_changed |= toggle(ui, &mut self.opts.gaming_mode).changed();
                },
            );
            setting_divider(ui);
            #[cfg(windows)]
            let details = "候補の行間、区切り線、文字の太さ、アクセントバーを調整します。";
            #[cfg(target_os = "linux")]
            let details =
                "候補の行間、区切り線、文字の太さ、アクセントバー、角丸、枠線、影を調整します。";
            #[cfg(not(any(windows, target_os = "linux")))]
            let details = "候補の行間、区切り線、角丸、枠線、影を調整します。";
            sweet_ui::disclosure_row(
                ui,
                "candidate_window_details",
                "詳細設定",
                details,
                |ui| {
                    setting_row(
                        ui,
                        "候補の行間",
                        "候補ウィンドウの行と行の間隔です（0〜16px）。",
                        |ui| {
                            display_changed |= fixed_point_slider(
                                ui,
                                &mut self.opts.candidate_row_gap,
                                10.0,
                                0.0..=16.0,
                                0.1,
                                "px",
                            );
                        },
                    );
                    setting_divider(ui);
                    #[cfg(any(windows, target_os = "linux"))]
                    {
                        let note = if cfg!(windows) {
                            "候補ウィンドウの文字の太さです。候補の行のフォントは「候補のフォント」、番号・フッター・入力プレビューは Segoe UI Variable Text を使います。"
                        } else {
                            "候補ウィンドウの文字の太さです。フォント自体の指定は fcitx5 の設定に従います。"
                        };
                        setting_row(ui, "文字の太さ", note, |ui| {
                            use sweet_engine::CandidateFontWeight;
                            let options = CandidateFontWeight::ALL.map(|s| {
                                let label = match s {
                                    CandidateFontWeight::Current => "フォントに従う",
                                    CandidateFontWeight::Light => "細い",
                                    CandidateFontWeight::Normal => "標準",
                                    CandidateFontWeight::Medium => "中",
                                    CandidateFontWeight::Semibold => "やや太い",
                                    CandidateFontWeight::Bold => "太い",
                                };
                                (s, label)
                            });
                            let before = self.opts.candidate_font_weight;
                            let selected = options
                                .iter()
                                .find(|(s, _)| *s == before)
                                .map_or("", |(_, label)| *label);
                            sweet_ui::dropdown(ui, "candidate_font_weight", selected).show_ui(
                                ui,
                                |ui| {
                                    for (s, label) in options {
                                        ui.selectable_value(
                                            &mut self.opts.candidate_font_weight,
                                            s,
                                            label,
                                        );
                                    }
                                },
                            );
                            display_changed |= self.opts.candidate_font_weight != before;
                        });
                    }
                    #[cfg(any(windows, target_os = "linux"))]
                    setting_divider(ui);
                    #[cfg(any(windows, target_os = "linux"))]
                    {
                        let note = if cfg!(windows) {
                            "選択中の候補の左にアクセント色のバーを表示します。色はテーマのアクセント色です。"
                        } else {
                            "選択中の候補の左（横並びでは下）にアクセント色のバーを表示します。色はテーマのアクセント色です。"
                        };
                        setting_row(ui, "選択行のアクセントバー", note, |ui| {
                            display_changed |=
                                toggle(ui, &mut self.opts.candidate_accent_bar).changed();
                        });
                    }
                    #[cfg(any(windows, target_os = "linux"))]
                    if self.opts.candidate_accent_bar {
                        setting_divider(ui);
                        setting_row(
                            ui,
                            "アクセントバーの太さ",
                            "アクセントバーの太さです（1.0〜8.0px）。",
                            |ui| {
                                display_changed |= fixed_point_slider(
                                    ui,
                                    &mut self.opts.candidate_accent_bar_width,
                                    10.0,
                                    1.0..=8.0,
                                    0.1,
                                    "px",
                                );
                            },
                        );
                    }
                    #[cfg(any(windows, target_os = "linux"))]
                    setting_divider(ui);
                    #[cfg(target_os = "linux")]
                    setting_row(
                        ui,
                        "読みの文字の大きさ",
                        "候補ウィンドウに出る読み（変換前の文字列）の文字の大きさです（0.5〜2.0倍）。",
                        |ui| {
                            display_changed |= fixed_point_slider(
                                ui,
                                &mut self.opts.candidate_reading_size,
                                100.0,
                                0.5..=2.0,
                                0.05,
                                "倍",
                            );
                        },
                    );
                    #[cfg(target_os = "linux")]
                    setting_divider(ui);
                    #[cfg(target_os = "linux")]
                    setting_row(
                        ui,
                        "読みの色",
                        "読みの文字の色を、テーマの色から選びます。",
                        |ui| {
                            use sweet_engine::ReadingColor;
                            let options = ReadingColor::ALL.map(|s| {
                                let label = match s {
                                    ReadingColor::Text => "文字色",
                                    ReadingColor::Sub => "補足色",
                                    ReadingColor::Accent => "アクセント色",
                                };
                                (s, label)
                            });
                            display_changed |= sweet_ui::segmented(
                                ui,
                                &mut self.opts.candidate_reading_color,
                                &options,
                            )
                            .changed();
                        },
                    );
                    #[cfg(target_os = "linux")]
                    setting_divider(ui);
                    #[cfg(target_os = "linux")]
                    setting_row(
                        ui,
                        "候補の番号ラベル",
                        "候補の前にある番号の表示形式です（縦並びのみ）。",
                        |ui| {
                            use sweet_engine::CandidateNumberLabelStyle;
                            let options = CandidateNumberLabelStyle::ALL.map(|s| {
                                let label = match s {
                                    CandidateNumberLabelStyle::Current => "1.（標準）",
                                    CandidateNumberLabelStyle::Bracket => "[1]",
                                    CandidateNumberLabelStyle::Circled => "\u{2460}",
                                    CandidateNumberLabelStyle::Hidden => "表示しない",
                                };
                                (s, label)
                            });
                            display_changed |= sweet_ui::segmented(
                                ui,
                                &mut self.opts.candidate_number_label_style,
                                &options,
                            )
                            .changed();
                        },
                    );
                    #[cfg(target_os = "linux")]
                    setting_divider(ui);
                    setting_row(
                        ui,
                        "候補どうしの区切り線",
                        "候補と候補の間に線を表示します。行間が 0 のときは線が候補に接します。",
                        |ui| {
                            display_changed |=
                                toggle(ui, &mut self.opts.candidate_separator).changed();
                        },
                    );
                    #[cfg(target_os = "linux")]
                    {
                        setting_divider(ui);
                        setting_row(
                            ui,
                            "変換中の文節を表示",
                            "変換中に、文節ごとに区切った変換結果を候補の上に表示します。アプリ側で文節の区切りが見えないとき（Wayland など）に使います。fcitx5 のみ。",
                            |ui| {
                                display_changed |=
                                    toggle(ui, &mut self.opts.candidate_segment_preview).changed();
                            },
                        );
                    }
                    #[cfg(not(windows))]
                    {
                        setting_divider(ui);
                        setting_row(
                            ui,
                            "候補ウィンドウの角丸",
                            "候補ウィンドウの四隅の丸みです（0〜16px）。",
                            |ui| {
                                let resp = sweet_ui::slider(
                                    ui,
                                    egui::Slider::new(
                                        &mut self.opts.candidate_corner_radius,
                                        0..=16,
                                    )
                                    .suffix("px"),
                                );
                                display_changed |= commit_slider(&resp);
                            },
                        );
                        setting_divider(ui);
                        setting_row(
                            ui,
                            "選択行の角丸",
                            "選択行（ハイライト）の四隅の丸みです（0〜16px）。",
                            |ui| {
                                display_changed |= fixed_point_slider(
                                    ui,
                                    &mut self.opts.candidate_selection_corner_radius,
                                    10.0,
                                    0.0..=16.0,
                                    0.1,
                                    "px",
                                );
                            },
                        );
                        setting_divider(ui);
                        setting_row(
                            ui,
                            "枠線の太さ",
                            "候補ウィンドウの枠線の太さです（0.5〜3.0px）。",
                            |ui| {
                                display_changed |= fixed_point_slider(
                                    ui,
                                    &mut self.opts.candidate_border_width,
                                    10.0,
                                    0.5..=3.0,
                                    0.1,
                                    "px",
                                );
                            },
                        );
                        setting_divider(ui);
                        setting_row(
                            ui,
                            "影の濃さ",
                            "候補ウィンドウの影の濃さです。0%で影を消します。",
                            |ui| {
                                let resp = sweet_ui::slider(
                                    ui,
                                    egui::Slider::new(&mut self.opts.candidate_shadow, 0..=200)
                                        .suffix("%"),
                                );
                                display_changed |= commit_slider(&resp);
                            },
                        );
                        setting_divider(ui);
                        setting_row(
                            ui,
                            "ゲーミングモードの枠線の太さ",
                            "ゲーミングモードの虹色の枠線の太さです（0.5〜3.0px）。",
                            |ui| {
                                display_changed |= fixed_point_slider(
                                    ui,
                                    &mut self.opts.candidate_gaming_border_width,
                                    10.0,
                                    0.5..=3.0,
                                    0.1,
                                    "px",
                                );
                            },
                        );
                    }
                },
            );
        });
        if display_changed {
            self.save();
            #[cfg(not(windows))]
            if self.status.as_ref().is_none_or(|(_, ok)| *ok) {
                fcitx_theme::reload_sweetui();
            }
        }

        section_header(ui, "アイコン");
        let mut icon_changes = icon_page::Changes::default();
        card_group(ui, |ui| {
            icon_changes = self.icons.ui(ui, &mut self.opts, &mut self.status);
        });
        if icon_changes.options {
            self.save();
        }
        if icon_changes.app_icon {
            let icon = icon_page::app_icon(self.opts.app_icon_style);
            #[cfg(windows)]
            self.taskbar_icon.set(&icon);
            ui.ctx()
                .send_viewport_cmd(egui::ViewportCommand::Icon(Some(std::sync::Arc::new(icon))));
        }

        section_header(ui, "カラーテーマ");
        let theme_change = theme_page::ui(
            ui,
            &mut self.opts.theme,
            &mut self.user_theme,
            &mut self.saved_user_themes,
            self.saved_user_themes_error.as_deref(),
            &mut self.user_theme_name,
        );
        section_header(ui, "テーマファイル");
        card_frame(ui).show(ui, |ui| {
            ui.set_width(ui.available_width());
            // The candidate window's shape settings only draw on Linux.
            #[cfg(windows)]
            let (about, appearance_label) = (
                "テーマ、ユーザーテーマ、保存したテーマを1つのファイルに書き出し、読み込みます。",
                "外観（テーマとユーザーテーマ）",
            );
            #[cfg(not(windows))]
            let (about, appearance_label) = (
                "候補ウィンドウの形、ユーザーテーマ、保存したテーマを1つのファイルに書き出し、読み込みます。",
                "外観（候補ウィンドウの形とユーザーテーマ）",
            );
            ui.label(RichText::new(about).small().weak());
            ui.add(
                egui::TextEdit::singleline(&mut self.theme_file)
                    .hint_text("ファイルのパス")
                    .desired_width(f32::INFINITY),
            );
            let path = self.theme_file.trim().trim_matches('"').to_string();
            let mut export_typed = false;
            let mut export_dialog = false;
            let mut import_typed = false;
            let mut import_dialog = false;
            ui.horizontal_wrapped(|ui| {
                sweet_ui::checkbox(ui, &mut self.theme_file_appearance, appearance_label);
                sweet_ui::checkbox(ui, &mut self.theme_file_presets, "保存したテーマ");
            });
            let selection = sweet_engine::theme_bundle::Selection {
                appearance: self.theme_file_appearance,
                presets: self.theme_file_presets,
            };
            let nothing_selected = !selection.appearance && !selection.presets;
            ui.horizontal_wrapped(|ui| {
                egui::ComboBox::from_id_salt("theme_file_export")
                    .selected_text("エクスポート")
                    .show_ui(ui, |ui| {
                        export_typed =
                            ui.selectable_label(false, "このファイルに上書き保存").clicked();
                        export_dialog =
                            ui.selectable_label(false, "場所を選択して保存").clicked();
                    });
                egui::ComboBox::from_id_salt("theme_file_import")
                    .selected_text("インポート")
                    .show_ui(ui, |ui| {
                        import_typed =
                            ui.selectable_label(false, "このファイルから読み込み").clicked();
                        import_dialog =
                            ui.selectable_label(false, "場所を選択して読み込み").clicked();
                    });
            });
            if (export_typed || export_dialog || import_typed || import_dialog) && nothing_selected
            {
                self.theme_file_message = Some((
                    "書き出す・読み込む項目を選んでください。".to_string(),
                    false,
                ));
            } else {
                // The file for the option chosen this frame; `None` when the dialog was cancelled.
                let request = if export_typed {
                    Some((true, Some(std::path::PathBuf::from(&path))))
                } else if export_dialog {
                    Some((true, theme_file_save_dialog()))
                } else if import_typed {
                    Some((false, Some(std::path::PathBuf::from(&path))))
                } else if import_dialog {
                    Some((false, theme_file_open_dialog()))
                } else {
                    None
                };
                if let Some((export, file)) = request {
                    match file {
                        Some(file) if !file.as_os_str().is_empty() => {
                            if export {
                                self.theme_file_message =
                                    Some(match paths::export_theme(&file, selection) {
                                        Ok(()) => (
                                            format!("テーマを書き出しました: {}", file.display()),
                                            true,
                                        ),
                                        Err(e) => (format!("書き出せませんでした: {e}"), false),
                                    });
                            } else {
                                // Reload even when the import failed part way, so that the window never
                                // writes back the values it had before.
                                let result = paths::import_theme(&file, selection);
                                self.reload_options();
                                self.user_theme = paths::load_user_theme();
                                match paths::load_saved_user_themes() {
                                    Ok(themes) => {
                                        self.saved_user_themes = themes;
                                        self.saved_user_themes_error = None;
                                    }
                                    Err(e) => {
                                        self.saved_user_themes_error = Some(e.to_string());
                                    }
                                }
                                #[cfg(not(windows))]
                                fcitx_theme::reload_sweetui();
                                self.theme_file_message = Some(match result {
                                    // The input method reads the saved theme when an
                                    // app gets focus, as after a theme change here.
                                    #[cfg(windows)]
                                    Ok(summary) if selection.appearance => (
                                        format!(
                                            "{} アプリを切り替えると反映されます。",
                                            import_message(summary)
                                        ),
                                        true,
                                    ),
                                    #[cfg(not(windows))]
                                    Ok(summary) if selection.appearance => {
                                        // Apply the look to fcitx5 the same way the color theme gallery does,
                                        // so that classicui changes too.
                                        match fcitx_theme::apply(self.opts.theme, &self.user_theme) {
                                            Ok(()) => (
                                                format!(
                                                    "{} fcitx5 に反映しました。",
                                                    import_message(summary)
                                                ),
                                                true,
                                            ),
                                            Err(e) => (
                                                format!(
                                                    "読み込みましたが、fcitx5 に反映できませんでした: {e}"
                                                ),
                                                false,
                                            ),
                                        }
                                    }
                                    Ok(summary) => (import_message(summary), true),
                                    Err(e) => (format!("読み込めませんでした: {e}"), false),
                                });
                            }
                        }
                        Some(_) => {
                            self.theme_file_message = Some((
                                "ファイルのパスを入力してください。".to_string(),
                                false,
                            ));
                        }
                        None => {}
                    }
                }
            }
            if let Some((msg, ok)) = &self.theme_file_message {
                let color = if *ok {
                    ui.visuals().weak_text_color()
                } else {
                    ui.visuals().error_fg_color
                };
                ui.label(RichText::new(msg).small().color(color));
            }
        });

        let mut save_ok = true;
        if theme_change.saved_themes_changed && self.saved_user_themes_error.is_none() {
            if let Err(e) = paths::save_saved_user_themes(&self.saved_user_themes) {
                self.status = Some((format!("保存できませんでした: {e}"), false));
                save_ok = false;
            } else if !theme_change.any() {
                self.status = Some(("ユーザーテーマを保存しました。".into(), true));
            }
        }
        if save_ok && theme_change.user_theme_edited {
            if let Err(e) = paths::save_user_theme(&self.user_theme) {
                self.status = Some((format!("保存できませんでした: {e}"), false));
                save_ok = false;
            } else if !theme_change.theme_selected {
                self.status = Some((
                    "保存しました。アプリを切り替えると反映されます。".into(),
                    true,
                ));
            }
        }
        if save_ok && theme_change.theme_selected {
            self.save();
            save_ok = self.status.as_ref().is_none_or(|(_, ok)| *ok);
        }
        if save_ok && theme_change.any() {
            #[cfg(not(windows))]
            {
                self.status = Some(
                    match fcitx_theme::apply(self.opts.theme, &self.user_theme) {
                        Ok(()) => ("fcitx5 のテーマに設定しました。".into(), true),
                        Err(e) => (e, false),
                    },
                );
            }
        }
        #[cfg(not(windows))]
        {
            ui.add_space(4.0);
            if ui.button("fcitx5 の標準テーマに戻す").clicked() {
                self.status = Some(match fcitx_theme::restore() {
                    Ok(()) => ("fcitx5 の標準テーマに戻しました。".into(), true),
                    Err(e) => (e, false),
                });
            }
        }
    }

    fn about_page(&mut self, ui: &mut egui::Ui) {
        card(
            ui,
            "Sweet IME",
            concat!("バージョン ", env!("CARGO_PKG_VERSION")),
            |ui| {
                ui.hyperlink_to(
                    "GitHub リポジトリ",
                    "https://github.com/frost-1256/sweet-ime",
                );
            },
        );
        self.server_autostart.show(ui);
        #[cfg(windows)]
        self.core_status.show(ui);
        if update_ui::section(ui, &mut self.updater, &mut self.opts.update_check) {
            self.save();
        }
        #[cfg(not(any(windows, target_os = "macos")))]
        update_ui::debug_section(ui, &mut self.notify_debug);
        card_frame(ui).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(RichText::new("ライセンス").size(15.5));
        // Set like the notes on other cards.
        ui.spacing_mut().item_spacing.y = sweet_ui::metrics::XS;
        for line in [
            "Sweet IME 本体: MIT License",
            "システム辞書: Mozc OSS 辞書(IPAdic・沖縄辞書を含む)。それぞれのライセンスに従います。",
            "追加語彙: SudachiDict (Works Applications Co., Ltd.、Apache License 2.0)",
            "絵文字の名前: gemoji (GitHub, Inc.) と emoji-data (Cal Henderson)、MIT License",
            "設定アプリのアイコン: Lucide (Lucide Icons and Contributors)、ISC License",
            "AI 変換モデル(任意・別途ダウンロード): zenz by Miwa Keita, CC BY-SA 4.0",
            "文脈統計表(任意・別途ダウンロード): JapaneseCorpus(日本語版 Wikipedia の執筆者、青空文庫)から集計、CC BY-SA 4.0",
        ] {
            ui.label(RichText::new(line).small().weak());
        }
        let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf()));
        let licenses = exe_dir.and_then(|d| {
            [d.join("licenses"), d.join("../share/sweet-ime/licenses"), d.join("../Resources/licenses")].into_iter().find(|p| p.exists())
        });
        if let Some(dir) = licenses {
            ui.add_space(sweet_ui::metrics::XS);
            if ui.button("ライセンス文書を開く").clicked() {
                open_folder(&dir);
            }
        }
    });
        #[cfg(windows)]
        diagnostic_log_card(ui, &mut self.status);
        if let Some(dir) = paths::config_dir() {
            card(ui, "設定フォルダー", &dir.to_string_lossy(), |ui| {
                if ui.button("開く").clicked() {
                    let _ = std::fs::create_dir_all(&dir);
                    open_folder(&dir);
                }
            });
        }
    }
}

/// The save dialog for an exported theme, starting with `theme.toml`.
#[cfg(not(target_os = "macos"))]
fn theme_file_save_dialog() -> Option<std::path::PathBuf> {
    rfd::FileDialog::new()
        .set_title("テーマを書き出す")
        .set_file_name("theme.toml")
        .add_filter("Sweet IME のテーマ", &["toml"])
        .save_file()
}

/// The open dialog for a theme file to import (`theme.toml` or legacy `theme.txt`).
#[cfg(not(target_os = "macos"))]
fn theme_file_open_dialog() -> Option<std::path::PathBuf> {
    rfd::FileDialog::new()
        .set_title("テーマを読み込む")
        .add_filter("Sweet IME のテーマ", &["toml", "txt"])
        .pick_file()
}

/// The message shown after an import, including how many presets were added or left out.
#[cfg(not(target_os = "macos"))]
fn import_message(summary: sweet_engine::theme_bundle::ImportSummary) -> String {
    match (summary.presets_added, summary.presets_skipped) {
        (0, 0) => "テーマを読み込みました。".to_string(),
        (added, 0) => format!("テーマを読み込みました。プリセットを {added} 件追加しました。"),
        (0, skipped) => format!(
            "テーマを読み込みました。同じ内容のプリセットが {skipped} 件あったため、追加しませんでした。"
        ),
        (added, skipped) => format!(
            "テーマを読み込みました。プリセットを {added} 件追加し、同じ内容の {skipped} 件は省きました。"
        ),
    }
}

/// The default theme file path: `theme.toml` in the settings folder.
#[cfg(not(target_os = "macos"))]
fn default_theme_file() -> String {
    sweet_engine::paths::config_file()
        .and_then(|p| p.parent().map(|dir| dir.join("theme.toml")))
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Closes open popups (such as dropdown lists) when the page scroll area moves,
/// so a popup never stays orphaned at the top edge after its anchor scrolls away.
/// Scrolling inside a tall popup's own scroll area leaves the page's offset
/// unchanged and keeps that popup open.
fn close_popups_on_scroll(ctx: &egui::Context, scroll_id: egui::Id, offset: egui::Vec2) {
    let key = scroll_id.with("sweet_last_offset");
    let prev = ctx.data(|d| d.get_temp::<egui::Vec2>(key));
    ctx.data_mut(|d| d.insert_temp(key, offset));
    if let Some(prev) = prev
        && (offset - prev).length_sq() > 0.25
        && egui::Popup::is_any_open(ctx)
    {
        egui::Popup::close_all(ctx);
        ctx.request_discard("close popup on page scroll");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_scroll_closes_open_dropdown_popup_and_idle_keeps_it_open() {
        let ctx = egui::Context::default();
        let scroll_id = egui::Id::unique("page_scroll_test");
        let combo_id = egui::Id::unique("dropdown_combo_test");

        let render = |open: bool, offset_y: f32| {
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    let resp = sweet_ui::dropdown(ui, combo_id, "Sweet IME デフォルト")
                        .show_ui(ui, |ui| {
                            let _ = ui.selectable_label(true, "Sweet IME デフォルト");
                            let _ = ui.selectable_label(false, "ATOK");
                        })
                        .response;
                    if open {
                        egui::Popup::open_id(ui.ctx(), egui::Popup::default_response_id(&resp));
                    }
                    close_popups_on_scroll(ui.ctx(), scroll_id, egui::vec2(0.0, offset_y));
                });
            });
            out.textures_delta.clear();
        };

        // Frame 1 opens the dropdown popup; frame 2 renders it open at offset 0.
        render(true, 0.0);
        render(false, 0.0);
        assert!(egui::Popup::is_any_open(&ctx));

        // Same page scroll offset (e.g., scrolling inside a tall dropdown): stays open.
        render(false, 0.0);
        assert!(egui::Popup::is_any_open(&ctx));

        // Page scrolls: popup closes immediately.
        render(false, 24.0);
        assert!(!egui::Popup::is_any_open(&ctx));
    }
}
