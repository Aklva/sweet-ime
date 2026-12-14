//! Review and manage the user's learned conversions.

use sweet_ui::eframe::egui::{self, Color32, RichText};
use sweet_ui::{
    card_frame, card_group, private_dot, section_header, setting_divider, setting_row,
    setting_row_custom, toggle,
};

use sweet_engine::learning::Learned;

use super::App;

const DAY: u64 = 24 * 3600;

/// Totals over the learned conversions, for the statistics card.
#[derive(Debug, PartialEq)]
struct LearningStats {
    words: usize,
    readings: usize,
    choices: u64,
    /// Words used within the last day, week and 30 days.
    recent: [usize; 3],
    /// The most chosen words: surface, reading, count.
    top: Vec<(String, String, u32)>,
}

impl LearningStats {
    fn new(learned: &[(String, Learned)], now: u64) -> Self {
        let within = |secs: u64| {
            learned
                .iter()
                .filter(|(_, e)| now.saturating_sub(e.last) < secs)
                .count()
        };
        let mut readings: Vec<&str> = learned.iter().map(|(r, _)| r.as_str()).collect();
        readings.sort_unstable();
        readings.dedup();
        let mut top: Vec<&(String, Learned)> = learned.iter().collect();
        // Most chosen first; the more recent one wins a tie.
        top.sort_by_key(|(_, e)| (std::cmp::Reverse(e.count), std::cmp::Reverse(e.last)));
        Self {
            words: learned.len(),
            readings: readings.len(),
            choices: learned.iter().map(|(_, e)| u64::from(e.count)).sum(),
            recent: [within(DAY), within(7 * DAY), within(30 * DAY)],
            top: top
                .into_iter()
                .take(5)
                .map(|(r, e)| (e.surface.clone(), r.clone(), e.count))
                .collect(),
        }
    }
}

fn learning_stats_card(ui: &mut egui::Ui, stats: &LearningStats) {
    section_header(ui, "学習の統計");
    card_frame(ui).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.columns(4, |cols| {
            let tiles = [
                (stats.words.to_string(), "覚えた単語"),
                (stats.readings.to_string(), "読みの種類"),
                (stats.choices.to_string(), "選んだ回数の合計"),
                (stats.recent[1].to_string(), "直近 7 日に使った単語"),
            ];
            for (col, (value, caption)) in cols.iter_mut().zip(tiles) {
                col.vertical(|ui| {
                    ui.label(RichText::new(value).size(22.0).strong());
                    ui.label(RichText::new(caption).small().weak());
                });
            }
        });
        ui.add_space(sweet_ui::metrics::S);
        ui.label(
            RichText::new(format!(
                "使った単語: 直近 24 時間 {} 件 / 7 日 {} 件 / 30 日 {} 件",
                stats.recent[0], stats.recent[1], stats.recent[2]
            ))
            .small()
            .weak(),
        );
        if !stats.top.is_empty() {
            ui.add_space(sweet_ui::metrics::S);
            ui.label(RichText::new("よく使う単語").size(15.5));
            for (rank, (surface, reading, count)) in stats.top.iter().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("{}.", rank + 1)).weak());
                    ui.label(RichText::new(surface).size(16.0));
                    ui.label(RichText::new(reading).weak());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add_space(sweet_ui::metrics::S);
                        ui.label(RichText::new(format!("{count} 回")).small().weak());
                    });
                });
            }
        }
    });
}

impl App {
    pub(super) fn learning_page(&mut self, ui: &mut egui::Ui) {
        let mut changed = false;
        let mut forget_within = None;
        section_header(ui, "プライバシー");
        card_group(ui, |ui| {
            let private = self.opts.private_mode;
            setting_row_custom(
                ui,
                "private_mode",
                |ui| {
                    ui.spacing_mut().item_spacing.y = sweet_ui::metrics::XS;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        private_dot(ui, private);
                        ui.label(RichText::new("プライベートモード").size(15.5));
                    });
                    ui.label(
                        RichText::new("学習・ユーザー辞書・外部辞書・クラウド候補・レポートを使わず、入力した内容を保存しません。")
                            .small()
                            .weak(),
                    );
                },
                |ui| {
                    changed |= toggle(ui, &mut self.opts.private_mode).changed();
                },
            );
            if self.opts.private_mode {
                setting_divider(ui);
                egui::Frame::new()
                    .inner_margin(sweet_ui::margin(sweet_ui::metrics::M, sweet_ui::metrics::M))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(
                                "学習・ユーザー辞書・クラウド候補・レポートは無効です。\
                                 これまでに覚えた内容は消えず、オフに戻すとまた使われます。",
                            )
                            .small()
                            .weak(),
                        );
                    });
            }
        });
        section_header(ui, "学習の設定");
        card_group(ui, |ui| {
            ui.add_enabled_ui(!self.opts.private_mode, |ui| {
                setting_row(
                    ui,
                    "学習する",
                    "選んだ候補を覚えて、次から優先します。オフにすると覚えた内容も使いません。",
                    |ui| {
                        changed |= toggle(ui, &mut self.opts.learning).changed();
                    },
                );
                setting_divider(ui);
                setting_row(
                    ui,
                    "パスワード欄では学習しない",
                    "パスワード欄やブラウザーのプライベートウィンドウで入力した内容は覚えません。",
                    |ui| {
                        changed |= toggle(ui, &mut self.opts.private_fields).changed();
                    },
                );
            });
            if self.history.is_some() {
                setting_divider(ui);
                setting_row(
                    ui,
                    "最近の学習を消す",
                    "うっかり覚えさせた変換を、時間を区切って取り消します。",
                    |ui| {
                        if ui.button("直近 24 時間").clicked() {
                            forget_within = Some((24 * 3600, "24 時間"));
                        }
                        if ui.button("直近 1 時間").clicked() {
                            forget_within = Some((3600, "1 時間"));
                        }
                    },
                );
            }
        });
        if changed {
            self.save();
        }
        let Some(_) = self.history else {
            ui.label("学習データの保存場所がわかりません。");
            return;
        };
        if let Some((secs, label)) = forget_within {
            let r = self
                .history
                .as_mut()
                .map(|h| h.forget_recent(std::time::Duration::from_secs(secs)));
            self.reload_history();
            self.status = match r {
                Some(Ok(n)) => Some((
                    format!("直近 {label}に使った学習データを {n} 件消しました。"),
                    true,
                )),
                Some(Err(e)) => Some((format!("消去できませんでした: {e}"), false)),
                None => None,
            };
        }

        if !self.learned.is_empty() {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            learning_stats_card(ui, &LearningStats::new(&self.learned, now));
        }

        section_header(ui, "学習履歴");
        card_frame(ui).show(ui, |ui| {
            ui.set_width(ui.available_width());
            if self.history.as_ref().is_some_and(|h| h.is_unreadable()) {
                ui.colored_label(
                    ui.visuals().error_fg_color,
                    "学習データを読み込めません。読み込めるまで学習データは書き換えません。",
                );
            }
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!("覚えた単語({} 件)", self.learned.len())).size(15.5),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if self.confirm_clear {
                        if ui.button("取り消し").clicked() {
                            self.confirm_clear = false;
                        }
                        let danger = egui::Button::new(
                            RichText::new("本当にすべて消去").color(Color32::WHITE),
                        )
                        .fill(Color32::from_rgb(196, 43, 28));
                        if ui.add(danger).clicked() {
                            let r = self.history.as_mut().map(|h| h.clear());
                            self.confirm_clear = false;
                            self.reload_history();
                            self.status = Some(match r {
                                Some(Ok(())) => ("学習データを消去しました。".into(), true),
                                Some(Err(e)) => (format!("消去できませんでした: {e}"), false),
                                None => return,
                            });
                        }
                    } else if ui
                        .add_enabled(!self.learned.is_empty(), egui::Button::new("すべて消去"))
                        .clicked()
                    {
                        self.confirm_clear = true;
                    }
                    if ui.button("更新").clicked() {
                        self.reload_history();
                    }
                });
            });
            ui.add(
                egui::TextEdit::singleline(&mut self.filter)
                    .hint_text("読みや単語で絞り込み")
                    .desired_width(f32::INFINITY),
            );
            let f = self.filter.trim();
            let rows: Vec<usize> = (0..self.learned.len())
                .filter(|&i| {
                    let (r, e) = &self.learned[i];
                    f.is_empty() || r.contains(f) || e.surface.contains(f)
                })
                .collect();
            if rows.is_empty() {
                let message = if self.learned.is_empty() {
                    "まだありません。変換で 2 番目以降の候補を選ぶと覚えます。"
                } else {
                    "読みや単語に一致する学習履歴はありません。"
                };
                ui.label(RichText::new(message).weak());
            }
            let mut forget = None;
            let row_h = 30.0;
            // Inside the page's scroll area the list only gets the room left
            // in view, down to egui's 64 points: keep it at its full height
            // and let the page scroll instead.
            let list_h = (rows.len() as f32 * (row_h + ui.spacing().item_spacing.y)).min(320.0);
            egui::ScrollArea::vertical()
                .id_salt("learned_words")
                .max_height(320.0)
                .min_scrolled_height(list_h)
                .auto_shrink([false, true])
                .show_rows(ui, row_h, rows.len(), |ui, range| {
                    for &i in &rows[range] {
                        let (reading, e) = &self.learned[i];
                        ui.horizontal(|ui| {
                            ui.set_min_height(row_h - 6.0);
                            ui.label(RichText::new(&e.surface).size(16.0));
                            ui.label(RichText::new(reading).weak());
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    ui.add_space(sweet_ui::metrics::S);
                                    if ui.small_button("削除").clicked() {
                                        forget = Some(i);
                                    }
                                    ui.label(
                                        RichText::new(format!("{} 回", e.count)).small().weak(),
                                    );
                                },
                            );
                        });
                    }
                });
            if let Some(i) = forget {
                let (reading, e) = self.learned[i].clone();
                if let Some(h) = &mut self.history {
                    h.forget(&reading, &e.surface);
                }
                self.reload_history();
            }
        });
        self.reports.ui(ui, &mut self.status);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(reading: &str, surface: &str, count: u32, last: u64) -> (String, Learned) {
        (
            reading.into(),
            Learned {
                surface: surface.into(),
                lid: 0,
                rid: 0,
                count,
                last,
            },
        )
    }

    #[test]
    fn stats_count_words_readings_choices_and_recent_use() {
        let now = 100 * DAY;
        let learned = [
            word("きかい", "機械", 3, now - 60),
            word("きかい", "機会", 1, now - 2 * DAY),
            word("めがね", "メガネ", 5, now - 10 * DAY),
            word("あらし", "荒らし", 1, now - 40 * DAY),
        ];
        let stats = LearningStats::new(&learned, now);
        assert_eq!(stats.words, 4);
        assert_eq!(stats.readings, 3);
        assert_eq!(stats.choices, 10);
        assert_eq!(stats.recent, [1, 2, 3]);
        assert_eq!(
            stats.top[..2],
            [
                ("メガネ".into(), "めがね".into(), 5),
                ("機械".into(), "きかい".into(), 3)
            ]
        );
    }

    #[test]
    fn stats_rank_ties_by_the_most_recent_use() {
        let learned = [word("あ", "亜", 1, 10), word("い", "胃", 1, 20)];
        let stats = LearningStats::new(&learned, 30);
        assert_eq!(stats.top[0].0, "胃");
    }
}
