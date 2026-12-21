//! The main window.

use crate::session::Session;
use gtk::{gdk, gio, glib, pango, prelude::*};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt::Write;
use std::rc::Rc;
use std::time::Duration;
use x86isa_core::{Mode, Program, asm, cpu::RSP, cpu::flag, disasm, listing, listing::Line, mem::EXEC};

const SAMPLE: &str = include_str!("../../../examples/fibonacci.s");
const FRAME: Duration = Duration::from_millis(16);
/// Simulation time per frame; the rest is left for the user interface.
const SLICE: Duration = Duration::from_millis(10);
const MEMORY_ROWS: u64 = 32;
const MEMORY_PAGE: u64 = MEMORY_ROWS * 16;
const CONSOLE_LIMIT: i32 = 1 << 20;
/// Registers in the order they are shown, by encoding; 16 is RIP.
const REGISTERS: [u8; 17] = [0, 3, 1, 2, 6, 7, 5, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16];
const FLAGS: [(&str, u64); 7] = [
    ("C", flag::CF),
    ("P", flag::PF),
    ("A", flag::AF),
    ("Z", flag::ZF),
    ("S", flag::SF),
    ("D", flag::DF),
    ("O", flag::OF),
];

/// Widgets of a disassembly row currently shown on screen.
struct Row {
    addr: u64,
    root: gtk::Box,
    gutter: gtk::Label,
}

pub struct Window {
    window: gtk::ApplicationWindow,
    source: gtk::TextView,
    pages: gtk::Notebook,
    lines: gio::ListStore,
    list: gtk::ListView,
    /// Position of each address in the list.
    positions: RefCell<HashMap<u64, u32>>,
    rows: RefCell<HashMap<u32, Row>>,
    registers: Vec<gtk::Entry>,
    register_names: Vec<gtk::Label>,
    flags: Vec<gtk::ToggleButton>,
    info: gtk::Label,
    memory_address: gtk::Entry,
    memory: gtk::TextView,
    memory_base: Cell<u64>,
    vectors: gtk::TextView,
    console: gtk::TextView,
    input: gtk::Entry,
    status: gtk::Label,
    position: gtk::Label,
    run_button: gtk::Button,
    file: RefCell<Option<gio::File>>,
    session: RefCell<Option<Session>>,
    /// Console bytes that end in an incomplete UTF-8 sequence.
    partial: RefCell<Vec<u8>>,
}

fn text_view(editable: bool) -> gtk::TextView {
    gtk::TextView::builder()
        .monospace(true)
        .editable(editable)
        .cursor_visible(editable)
        .left_margin(8)
        .right_margin(8)
        .top_margin(6)
        .bottom_margin(6)
        .build()
}

fn scrolled(child: &impl IsA<gtk::Widget>) -> gtk::ScrolledWindow {
    gtk::ScrolledWindow::builder().child(child).hexpand(true).vexpand(true).build()
}

fn mono_label(chars: i32) -> gtk::Label {
    gtk::Label::builder().width_chars(chars).xalign(0.0).css_classes(["mono"]).build()
}

/// Accepts `0x`-prefixed or bare hexadecimal.
fn parse_hex(text: &str) -> Option<u64> {
    let t = text.trim();
    let t = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")).unwrap_or(t);
    // from_str_radix would accept a sign.
    if t.starts_with('+') { None } else { u64::from_str_radix(&t.replace('_', ""), 16).ok() }
}

fn buffer_text(view: &gtk::TextView) -> String {
    let b = view.buffer();
    b.text(&b.start_iter(), &b.end_iter(), true).into()
}

impl Window {
    pub fn new(app: &gtk::Application) -> Rc<Self> {
        let css = gtk::CssProvider::new();
        css.load_from_string(include_str!("style.css"));
        if let Some(display) = gdk::Display::default() {
            let priority = gtk::STYLE_PROVIDER_PRIORITY_APPLICATION;
            gtk::style_context_add_provider_for_display(&display, &css, priority);
        }

        let source = text_view(true);
        source.buffer().set_enable_undo(true);
        source.buffer().set_text(SAMPLE);
        source.buffer().set_modified(false);

        let run_button = gtk::Button::builder().action_name("win.run").build();
        let registers: Vec<_> = REGISTERS
            .iter()
            .map(|_| gtk::Entry::builder().width_chars(17).max_width_chars(17).css_classes(["mono"]).build())
            .collect();
        let flags: Vec<_> =
            FLAGS.iter().map(|(name, _)| gtk::ToggleButton::with_label(name)).collect();
        let lines = gio::ListStore::new::<glib::BoxedAnyObject>();

        let this = Rc::new(Self {
            window: gtk::ApplicationWindow::builder()
                .application(app)
                .title("x86isa")
                .default_width(1180)
                .default_height(800)
                .build(),
            source,
            pages: gtk::Notebook::new(),
            list: gtk::ListView::new(
                Some(gtk::NoSelection::new(Some(lines.clone()))),
                None::<gtk::SignalListItemFactory>,
            ),
            lines,
            positions: RefCell::default(),
            rows: RefCell::default(),
            registers,
            register_names: REGISTERS
                .iter()
                .map(|_| gtk::Label::builder().xalign(1.0).css_classes(["mono"]).build())
                .collect(),
            flags,
            info: mono_label(22),
            memory_address: gtk::Entry::builder()
                .width_chars(18)
                .css_classes(["mono"])
                .tooltip_text("Address (hexadecimal) or symbol")
                .build(),
            memory: text_view(false),
            memory_base: Cell::new(0),
            vectors: text_view(false),
            console: text_view(false),
            input: gtk::Entry::builder()
                .hexpand(true)
                .css_classes(["mono"])
                .placeholder_text("Type a line of input for the program and press Enter")
                .build(),
            status: gtk::Label::builder()
                .xalign(0.0)
                .hexpand(true)
                .ellipsize(pango::EllipsizeMode::End)
                .build(),
            position: gtk::Label::new(Some("Line 1")),
            run_button,
            file: RefCell::default(),
            session: RefCell::default(),
            partial: RefCell::default(),
        });
        this.build_layout();
        this.build_disassembly();
        this.connect_signals();
        this.add_actions(app);
        this.update_title();
        this.set_status("Press Assemble to build the program");
        this.refresh();
        this
    }

    pub fn present(&self) {
        self.window.present();
    }

    fn build_layout(&self) {
        let header = gtk::HeaderBar::new();
        let button = |icon: &str, action: &str, tip: &str| {
            gtk::Button::builder().icon_name(icon).action_name(action).tooltip_text(tip).build()
        };
        header.pack_start(&button("document-open-symbolic", "win.open", "Open (Ctrl+O)"));
        header.pack_start(&button("document-save-symbolic", "win.save", "Save source (Ctrl+S)"));
        let text_button = |label: &str, action: &str, tip: &str| {
            gtk::Button::builder().label(label).action_name(action).tooltip_text(tip).build()
        };
        header.pack_start(&text_button("Assemble", "win.assemble", "Assemble and load (Ctrl+Enter)"));
        self.run_button.set_tooltip_text(Some("Run or pause (F5)"));
        header.pack_start(&self.run_button);
        header.pack_start(&text_button("Step", "win.step", "Execute one instruction (F11)"));
        header.pack_start(&text_button("Step Over", "win.step-over", "Run through a call (F10)"));
        header.pack_start(&text_button("Reset", "win.reset", "Restart the program (Ctrl+R)"));
        self.window.set_titlebar(Some(&header));

        self.pages.append_page(&scrolled(&self.source), Some(&gtk::Label::new(Some("Source"))));
        self.pages.append_page(&scrolled(&self.list), Some(&gtk::Label::new(Some("Disassembly"))));

        // Memory
        let bar = gtk::Box::new(gtk::Orientation::Horizontal, 6);
        bar.append(&self.memory_address);
        bar.append(&button("go-up-symbolic", "win.memory-up", "Previous page"));
        bar.append(&button("go-down-symbolic", "win.memory-down", "Next page"));
        bar.set_margin_start(6);
        bar.set_margin_top(4);
        let memory = gtk::Box::new(gtk::Orientation::Vertical, 4);
        memory.append(&bar);
        memory.append(&scrolled(&self.memory));

        self.console.set_wrap_mode(gtk::WrapMode::WordChar);
        let bottom = gtk::Notebook::new();
        let input = gtk::Box::new(gtk::Orientation::Horizontal, 6);
        input.append(&self.input);
        input.append(&text_button("End Input", "win.end-input", "Close the program's standard input"));
        let console = gtk::Box::new(gtk::Orientation::Vertical, 0);
        console.append(&scrolled(&self.console));
        console.append(&input);
        bottom.append_page(&console, Some(&gtk::Label::new(Some("Console"))));
        bottom.append_page(&memory, Some(&gtk::Label::new(Some("Memory"))));
        bottom.append_page(&scrolled(&self.vectors), Some(&gtk::Label::new(Some("SSE / x87"))));

        // Registers
        let grid = gtk::Grid::builder().row_spacing(2).column_spacing(8).build();
        grid.add_css_class("registers");
        for (i, entry) in self.registers.iter().enumerate() {
            grid.attach(&self.register_names[i], 0, i as i32, 1, 1);
            grid.attach(entry, 1, i as i32, 1, 1);
        }
        let flags = gtk::Box::new(gtk::Orientation::Horizontal, 2);
        flags.add_css_class("flags");
        for f in &self.flags {
            flags.append(f);
        }
        let side = gtk::Box::new(gtk::Orientation::Vertical, 10);
        side.set_margin_start(10);
        side.set_margin_end(10);
        side.set_margin_top(10);
        side.append(&grid);
        side.append(&flags);
        side.append(&self.info);
        let side = gtk::ScrolledWindow::builder()
            .child(&side)
            .hscrollbar_policy(gtk::PolicyType::Never)
            .build();

        let left = gtk::Paned::builder()
            .orientation(gtk::Orientation::Vertical)
            .start_child(&self.pages)
            .end_child(&bottom)
            .position(480)
            .shrink_start_child(false)
            .shrink_end_child(false)
            .build();
        let main = gtk::Paned::builder()
            .start_child(&left)
            .end_child(&side)
            .resize_end_child(false)
            .shrink_end_child(false)
            .vexpand(true)
            .build();
        let status = gtk::Box::new(gtk::Orientation::Horizontal, 12);
        status.add_css_class("status");
        status.append(&self.status);
        status.append(&self.position);
        let root = gtk::Box::new(gtk::Orientation::Vertical, 0);
        root.append(&main);
        root.append(&status);
        self.window.set_child(Some(&root));
    }

    fn build_disassembly(self: &Rc<Self>) {
        let factory = gtk::SignalListItemFactory::new();
        let weak = Rc::downgrade(self);
        factory.connect_setup(move |_, item| {
            let item = item.downcast_ref::<gtk::ListItem>().unwrap();
            let root = gtk::Box::new(gtk::Orientation::Vertical, 0);
            let symbol = mono_label(0);
            symbol.add_css_class("symbol");
            let columns = gtk::Box::new(gtk::Orientation::Horizontal, 12);
            columns.add_css_class("row");
            let gutter = mono_label(2);
            gutter.add_css_class("gutter");
            gutter.set_tooltip_text(Some("Click to toggle a breakpoint"));
            columns.append(&gutter);
            columns.append(&mono_label(12));
            columns.append(&mono_label(24));
            columns.append(&mono_label(0));
            root.append(&symbol);
            root.append(&columns);
            item.set_child(Some(&root));

            let click = gtk::GestureClick::new();
            let (weak, item) = (weak.clone(), item.downgrade());
            click.connect_released(move |_, _, _, _| {
                if let (Some(this), Some(item)) = (weak.upgrade(), item.upgrade())
                    && let Some(object) = item.item().and_downcast::<glib::BoxedAnyObject>()
                {
                    let addr = object.borrow::<Line>().addr;
                    this.toggle_breakpoint(addr);
                }
            });
            gutter.add_controller(click);
        });
        let weak = Rc::downgrade(self);
        factory.connect_bind(move |_, item| {
            let item = item.downcast_ref::<gtk::ListItem>().unwrap();
            let object = item.item().and_downcast::<glib::BoxedAnyObject>().unwrap();
            let line = object.borrow::<Line>();
            let root = item.child().unwrap();
            let symbol = root.first_child().and_downcast::<gtk::Label>().unwrap();
            let columns = symbol.next_sibling().and_downcast::<gtk::Box>().unwrap();
            symbol.set_visible(line.label.is_some());
            symbol.set_text(&line.label.as_ref().map_or(String::new(), |l| format!("{l}:")));
            let gutter = columns.first_child().and_downcast::<gtk::Label>().unwrap();
            let mut cell = gutter.clone();
            for text in [&format!("{:x}", line.addr), &line.encoding, &line.text] {
                cell = cell.next_sibling().and_downcast::<gtk::Label>().unwrap();
                cell.set_text(text);
            }
            if let Some(this) = weak.upgrade() {
                let row = Row { addr: line.addr, root: columns, gutter };
                this.update_row(&row);
                this.rows.borrow_mut().insert(item.position(), row);
            }
        });
        let weak = Rc::downgrade(self);
        factory.connect_unbind(move |_, item| {
            let item = item.downcast_ref::<gtk::ListItem>().unwrap();
            let Some(columns) = item.child().and_then(|c| c.last_child()) else { return };
            if let Some(this) = weak.upgrade() {
                // Another item may already have been bound at this position.
                this.rows.borrow_mut().retain(|_, row| *row.root.upcast_ref::<gtk::Widget>() != columns);
            }
        });
        self.list.set_factory(Some(&factory));
    }

    fn connect_signals(self: &Rc<Self>) {
        for (i, entry) in self.registers.iter().enumerate() {
            let weak = Rc::downgrade(self);
            entry.connect_activate(move |entry| {
                let Some(this) = weak.upgrade() else { return };
                let bits = 8 * this.word() as u32;
                match parse_hex(&entry.text()).filter(|v| v >> (bits - 1) >> 1 == 0) {
                    Some(v) => {
                        if let Some(s) = this.session.borrow_mut().as_mut() {
                            match REGISTERS[i] {
                                16 => s.cpu.rip = v,
                                n => s.cpu.r[n as usize] = v,
                            }
                        }
                        this.set_status(&format!("{} set to {v:#x}", register_name(i, this.word())));
                    }
                    None => this.set_status(&format!("Not a {bits}-bit hexadecimal number")),
                }
                this.refresh();
            });
        }
        for (i, button) in self.flags.iter().enumerate() {
            let weak = Rc::downgrade(self);
            button.connect_clicked(move |button| {
                let Some(this) = weak.upgrade() else { return };
                let on = button.is_active();
                if let Some(s) = this.session.borrow_mut().as_mut() {
                    s.cpu.set_flag(FLAGS[i].1, on);
                }
                this.refresh();
            });
        }
        let weak = Rc::downgrade(self);
        self.memory_address.connect_activate(move |entry| {
            let Some(this) = weak.upgrade() else { return };
            let text = entry.text();
            let symbol = this.session.borrow().as_ref().and_then(|s| {
                s.program.symbols.iter().find(|(_, n)| n.as_str() == text.trim()).map(|(a, _)| *a)
            });
            match symbol.or_else(|| parse_hex(&text)) {
                Some(a) => this.show_memory(a),
                None => this.set_status("Not an address or a known symbol"),
            }
        });
        let weak = Rc::downgrade(self);
        self.input.connect_activate(move |entry| {
            let Some(this) = weak.upgrade() else { return };
            let line = format!("{}\n", entry.text());
            match this.session.borrow_mut().as_mut() {
                Some(s) if !s.cpu.input_closed => s.cpu.input.extend(line.bytes()),
                _ => return,
            }
            entry.set_text("");
            this.flush_output();
            this.print(&line);
        });
        let weak = Rc::downgrade(self);
        self.source.buffer().connect_cursor_position_notify(move |b| {
            if let Some(this) = weak.upgrade() {
                let line = b.iter_at_offset(b.cursor_position()).line() + 1;
                this.position.set_text(&format!("Line {line}"));
            }
        });
        let weak = Rc::downgrade(self);
        self.source.buffer().connect_modified_changed(move |_| {
            if let Some(this) = weak.upgrade() {
                this.update_title();
            }
        });
        // The handler owns the window state for as long as the window exists.
        let this = self.clone();
        self.window.connect_close_request(move |_| {
            if !this.source.buffer().is_modified() {
                return glib::Propagation::Proceed;
            }
            let window = this.window.clone();
            this.confirm_discard(move |_| window.destroy());
            glib::Propagation::Stop
        });
    }

    fn add_actions(self: &Rc<Self>, app: &gtk::Application) {
        let actions: [(&str, &[&str], fn(&Rc<Self>)); 10] = [
            ("open", &["<Control>o"], |w| w.confirm_discard(Self::open_dialog)),
            ("save", &["<Control>s"], Self::save),
            ("assemble", &["<Control>Return"], |w| w.assemble()),
            ("run", &["F5"], Self::run_or_pause),
            ("step", &["F11"], |w| w.step()),
            ("step-over", &["F10"], Self::step_over),
            ("reset", &["<Control>r"], |w| w.reset()),
            ("end-input", &[], |w| w.end_input()),
            ("memory-up", &[], |w| w.show_memory(w.memory_base.get().wrapping_sub(MEMORY_PAGE))),
            ("memory-down", &[], |w| w.show_memory(w.memory_base.get().wrapping_add(MEMORY_PAGE))),
        ];
        for (name, accels, handler) in actions {
            let action = gio::SimpleAction::new(name, None);
            let weak = Rc::downgrade(self);
            action.connect_activate(move |_, _| {
                if let Some(this) = weak.upgrade() {
                    handler(&this);
                }
            });
            self.window.add_action(&action);
            app.set_accels_for_action(&format!("win.{name}"), accels);
        }
    }

    fn enable(&self, action: &str, on: bool) {
        if let Some(a) = self.window.lookup_action(action).and_downcast::<gio::SimpleAction>() {
            a.set_enabled(on);
        }
    }

    // ---- Files ----

    fn update_title(&self) {
        let name = self.file.borrow().as_ref().and_then(|f| f.basename());
        let name = name.map_or("Untitled".into(), |n| n.display().to_string());
        let mark = if self.source.buffer().is_modified() { "*" } else { "" };
        self.window.set_title(Some(&format!("{mark}{name} - x86isa")));
    }

    /// Call `then` once unsaved source changes are out of the way.
    fn confirm_discard(self: &Rc<Self>, then: impl FnOnce(&Rc<Self>) + 'static) {
        if !self.source.buffer().is_modified() {
            return then(self);
        }
        let dialog = gtk::AlertDialog::builder()
            .modal(true)
            .message("Discard unsaved changes?")
            .detail("The assembly source has been modified.")
            .buttons(["Cancel", "Discard"])
            .cancel_button(0)
            .default_button(0)
            .build();
        let this = self.clone();
        dialog.choose(Some(&self.window), gio::Cancellable::NONE, move |answer| {
            if answer == Ok(1) {
                then(&this);
            }
        });
    }

    fn open_dialog(self: &Rc<Self>) {
        let this = self.clone();
        let dialog = gtk::FileDialog::builder().title("Open source, ELF or binary").build();
        dialog.open(Some(&self.window), gio::Cancellable::NONE, move |result| {
            if let Ok(file) = result {
                this.open(&file);
            }
        });
    }

    /// Open assembly source in the editor, or load an ELF or raw binary directly.
    pub fn open(&self, file: &gio::File) {
        let name = file.basename().unwrap_or_default();
        let data = match file.load_contents(gio::Cancellable::NONE) {
            Ok((data, _)) => data,
            Err(e) => return self.set_status(&format!("Cannot open {}: {e}", name.display())),
        };
        let is_source = name.extension().is_some_and(|e| e.eq_ignore_ascii_case("s"));
        if !is_source {
            match Program::parse(&data).and_then(|p| self.load(p)) {
                Ok(()) => self.set_status(&format!("Loaded {}", name.display())),
                Err(e) => self.set_status(&format!("Cannot load {}: {e}", name.display())),
            }
            return;
        }
        let Ok(text) = std::str::from_utf8(&data) else {
            return self.set_status(&format!("{} is not UTF-8 text", name.display()));
        };
        self.file.replace(Some(file.clone()));
        let buffer = self.source.buffer();
        buffer.set_text(text);
        buffer.set_modified(false);
        buffer.place_cursor(&buffer.start_iter());
        self.update_title();
        self.pages.set_current_page(Some(0));
        self.set_status(&format!("Opened {}", name.display()));
    }

    fn save(self: &Rc<Self>) {
        if let Some(file) = self.file.borrow().clone() {
            return self.save_to(&file);
        }
        let this = self.clone();
        let dialog = gtk::FileDialog::builder().title("Save source").initial_name("program.s").build();
        dialog.save(Some(&self.window), gio::Cancellable::NONE, move |result| {
            if let Ok(file) = result {
                this.save_to(&file);
            }
        });
    }

    fn save_to(&self, file: &gio::File) {
        let text = buffer_text(&self.source);
        let flags = gio::FileCreateFlags::NONE;
        match file.replace_contents(text.as_bytes(), None, false, flags, gio::Cancellable::NONE) {
            Ok(_) => {
                self.file.replace(Some(file.clone()));
                self.source.buffer().set_modified(false);
                self.update_title();
                self.set_status("Saved");
            }
            Err(e) => self.set_status(&format!("Cannot save: {e}")),
        }
    }

    // ---- Program control ----

    fn assemble(&self) {
        match asm::assemble(&buffer_text(&self.source)).and_then(|p| self.load(p)) {
            Ok(()) => self.set_status("Assembled; ready to run"),
            Err(e) => {
                self.console.buffer().set_text("");
                self.print(&format!("{e}\n"));
                self.set_status("Assembly failed; see the console");
                self.go_to_error(&e);
            }
        }
    }

    /// Put the cursor on the line named by the first `source.s:LINE:` diagnostic.
    fn go_to_error(&self, message: &str) {
        let line = message.split("source.s:").skip(1).find_map(|t| {
            t.split(':').next().and_then(|n| n.trim().parse::<i32>().ok())
        });
        if let Some(line) = line {
            let buffer = self.source.buffer();
            if let Some(iter) = buffer.iter_at_line(line - 1) {
                buffer.place_cursor(&iter);
                self.pages.set_current_page(Some(0));
                self.source.scroll_to_mark(&buffer.get_insert(), 0.1, false, 0.0, 0.0);
                self.source.grab_focus();
            }
        }
    }

    fn load(&self, program: Program) -> Result<(), String> {
        let session = Session::new(program)?;
        let lines = listing::listing(&session.program);
        // Start with the program's data, or its stack if it has none.
        let data = session.program.segments.iter().find(|s| s.prot & EXEC == 0 && s.prot & 2 != 0);
        let memory = data.map_or(session.cpu.r[RSP], |s| s.addr);
        self.positions.replace(lines.iter().enumerate().map(|(k, l)| (l.addr, k as u32)).collect());
        self.session.replace(Some(session));
        let objects: Vec<_> = lines.into_iter().map(glib::BoxedAnyObject::new).collect();
        self.lines.splice(0, self.lines.n_items(), &objects);
        self.clear_console();
        self.pages.set_current_page(Some(1));
        self.show_memory(memory);
        self.refresh();
        Ok(())
    }

    fn run_or_pause(self: &Rc<Self>) {
        let running = match self.session.borrow_mut().as_mut() {
            None => return,
            Some(s) if s.is_running() => {
                s.pause();
                false
            }
            Some(s) if s.can_run() => {
                s.start();
                true
            }
            Some(_) => return,
        };
        if running {
            self.set_status("Running");
            self.animate();
        } else {
            self.set_status("Paused");
        }
        self.refresh();
    }

    /// Drive the running session from the main loop, one slice per frame.
    fn animate(self: &Rc<Self>) {
        let weak = Rc::downgrade(self);
        glib::timeout_add_local(FRAME, move || {
            let Some(this) = weak.upgrade() else { return glib::ControlFlow::Break };
            let (stop, running) = match this.session.borrow_mut().as_mut() {
                Some(s) if s.is_running() => (s.advance(SLICE), s.is_running()),
                _ => return glib::ControlFlow::Break,
            };
            let waiting = this.session.borrow().as_ref().is_some_and(Session::is_waiting);
            if let Some(stop) = stop {
                this.set_status(&capitalize(&stop.to_string()));
            } else if !running {
                this.set_status("Stepped over call");
            } else {
                this.set_status(if waiting { "Waiting for input" } else { "Running" });
            }
            if running {
                this.flush_output();
                this.update_info();
                glib::ControlFlow::Continue
            } else {
                this.refresh();
                glib::ControlFlow::Break
            }
        });
    }

    fn step(&self) {
        let stop = match self.session.borrow_mut().as_mut() {
            Some(s) if s.can_run() => s.step(),
            _ => return,
        };
        self.set_status(&stop.map_or("Stepped".into(), |s| capitalize(&s.to_string())));
        self.refresh();
    }

    fn step_over(self: &Rc<Self>) {
        let started = match self.session.borrow_mut().as_mut() {
            Some(s) if s.can_run() => s.start_over(),
            _ => return,
        };
        if started {
            self.set_status("Running over call");
            self.animate();
            self.refresh();
        } else {
            self.step();
        }
    }

    fn reset(&self) {
        let result = match self.session.borrow_mut().as_mut() {
            Some(s) => s.reset(),
            None => return,
        };
        self.clear_console();
        self.set_status(&result.err().unwrap_or("Reset".into()));
        self.refresh();
    }

    fn end_input(&self) {
        if let Some(s) = self.session.borrow_mut().as_mut() {
            s.cpu.input_closed = true;
        }
        self.refresh();
    }

    fn toggle_breakpoint(&self, addr: u64) {
        if let Some(s) = self.session.borrow_mut().as_mut()
            && !s.cpu.breakpoints.remove(&addr)
        {
            s.cpu.breakpoints.insert(addr);
        }
        self.update_rows();
    }

    // ---- Views ----

    fn set_status(&self, text: &str) {
        self.status.set_text(text.lines().next().unwrap_or(""));
        self.status.set_tooltip_text(Some(text));
    }

    fn update_row(&self, row: &Row) {
        let session = self.session.borrow();
        let Some(s) = session.as_ref() else { return };
        let mark = if s.cpu.breakpoints.contains(&row.addr) { "●" } else { "·" };
        row.gutter.set_text(mark);
        if s.cpu.rip == row.addr && !s.is_running() {
            row.root.add_css_class("current");
        } else {
            row.root.remove_css_class("current");
        }
    }

    fn update_rows(&self) {
        for row in self.rows.borrow().values() {
            self.update_row(row);
        }
    }

    /// Bring every view in line with the session.
    fn refresh(&self) {
        self.flush_output();
        let (loaded, running, can_run) = match self.session.borrow().as_ref() {
            Some(s) => (true, s.is_running(), s.can_run()),
            None => (false, false, false),
        };
        self.run_button.set_label(if running { "Pause" } else { "Run" });
        self.enable("run", running || can_run);
        self.enable("step", can_run);
        self.enable("step-over", can_run);
        self.enable("reset", loaded);
        let open = self.session.borrow().as_ref().is_some_and(|s| !s.cpu.input_closed);
        self.enable("end-input", open);
        self.input.set_sensitive(open);
        for (i, entry) in self.registers.iter().enumerate() {
            entry.set_sensitive(loaded && !running);
            let n = REGISTERS[i];
            let word = self.word();
            let exists = word == 8 || !(8..16).contains(&n);
            entry.set_visible(exists);
            self.register_names[i].set_visible(exists);
            self.register_names[i].set_text(&register_name(i, word));
            entry.remove_css_class("changed");
            if let Some(s) = self.session.borrow().as_ref() {
                let v = if n == 16 { s.cpu.rip } else { s.cpu.r[n as usize] };
                entry.set_text(&format!("{v:0width$x}", width = 2 * word as usize));
                if s.changed(n) {
                    entry.add_css_class("changed");
                }
            }
        }
        for (i, button) in self.flags.iter().enumerate() {
            button.set_sensitive(loaded && !running);
            if let Some(s) = self.session.borrow().as_ref() {
                button.set_active(s.cpu.flag(FLAGS[i].1));
            }
        }
        self.update_info();
        self.update_memory();
        self.update_vectors();
        self.update_rows();
        if loaded && !running {
            self.scroll_to_pc();
        }
    }

    fn update_info(&self) {
        let session = self.session.borrow();
        let Some(s) = session.as_ref() else { return };
        let c = &s.cpu;
        self.info.set_text(&format!(
            "FLAGS  {:08x}\nMXCSR  {:08x}\nFS     {:x}\nGS     {:x}\nInstr  {}",
            c.flags, c.mxcsr, c.fs_base, c.gs_base, c.instructions
        ));
    }

    /// Size of a general register in the loaded program.
    fn word(&self) -> u8 {
        let mode = self.session.borrow().as_ref().map_or(Mode::Bits64, |s| s.program.mode);
        if mode == Mode::Bits64 { 8 } else { 4 }
    }

    fn scroll_to_pc(&self) {
        let Some(pc) = self.session.borrow().as_ref().map(|s| s.cpu.rip) else { return };
        let position = self.positions.borrow().get(&pc).copied();
        if let Some(i) = position {
            self.list.scroll_to(i, gtk::ListScrollFlags::NONE, None);
        }
    }

    fn show_memory(&self, addr: u64) {
        self.memory_base.set(addr & !15);
        self.memory_address.set_text(&format!("{:#x}", addr & !15));
        self.update_memory();
    }

    fn update_memory(&self) {
        let session = self.session.borrow();
        let Some(s) = session.as_ref() else { return };
        let mut text = String::new();
        for row in 0..MEMORY_ROWS {
            let addr = self.memory_base.get().wrapping_add(row * 16);
            let _ = write!(text, "{addr:012x}  ");
            let mut ascii = String::new();
            for i in 0..16 {
                match s.cpu.mem.byte(addr.wrapping_add(i)) {
                    Some(b) => {
                        let _ = write!(text, "{b:02x} ");
                        ascii.push(if (0x20..0x7f).contains(&b) { b as char } else { '.' });
                    }
                    None => text.push_str("-- "),
                }
                if i == 7 {
                    text.push(' ');
                }
            }
            let _ = writeln!(text, " {ascii}");
        }
        text.pop();
        self.memory.buffer().set_text(&text);
    }

    /// Each XMM register in hexadecimal, as two doubles and as four floats, lowest first,
    /// and then the x87 stack.
    fn update_vectors(&self) {
        let session = self.session.borrow();
        let Some(s) = session.as_ref() else { return };
        let mut text = format!("{:5}  {:33}  {:^25}  {:^47}", "", "hexadecimal", "f64", "f32");
        let count = if s.program.mode == Mode::Bits64 { 16 } else { 8 };
        for (n, &x) in s.cpu.xmm.iter().take(count).enumerate() {
            let (high, low) = ((x >> 64) as u64, x as u64);
            let _ = write!(text, "\nxmm{n:<2}  {high:016x} {low:016x} ");
            for v in [low, high] {
                let _ = write!(text, " {:>12}", number(f64::from_bits(v)));
            }
            text.push(' ');
            for k in 0..4 {
                let _ = write!(text, " {:>11}", number(f32::from_bits((x >> (32 * k)) as u32) as f64));
            }
        }
        for n in 0..8 {
            let _ = write!(text, "\nst({n})  ");
            match (s.cpu.fpu.st(n), s.cpu.fpu.value(n)) {
                (Some((mant, se)), Some(v)) => {
                    let _ = write!(text, "{:>16} {mant:016x}  {:>12}", format!("{se:04x}"), number(v));
                }
                _ => text.push_str("empty"),
            }
        }
        self.vectors.buffer().set_text(&text);
    }

    fn clear_console(&self) {
        self.partial.borrow_mut().clear();
        self.console.buffer().set_text("");
    }

    fn print(&self, text: &str) {
        let buffer = self.console.buffer();
        buffer.insert(&mut buffer.end_iter(), text);
        let excess = buffer.char_count() - CONSOLE_LIMIT;
        if excess > 0 {
            buffer.delete(&mut buffer.start_iter(), &mut buffer.iter_at_offset(excess));
        }
        self.console.scroll_to_iter(&mut buffer.end_iter(), 0.0, false, 0.0, 0.0);
    }

    fn flush_output(&self) {
        let new = match self.session.borrow_mut().as_mut() {
            Some(s) if !s.cpu.output.is_empty() => std::mem::take(&mut s.cpu.output),
            _ => return,
        };
        let mut pending = self.partial.borrow_mut();
        pending.extend(new);
        let keep = match std::str::from_utf8(&pending) {
            Err(e) if e.error_len().is_none() => pending.len() - e.valid_up_to(),
            _ => 0,
        };
        let complete = pending.len() - keep;
        let rest = pending.split_off(complete);
        // GTK text cannot contain NUL.
        let text = String::from_utf8_lossy(&pending).replace('\0', "\u{fffd}");
        *pending = rest;
        self.print(&text);
    }
}

/// A compact decimal rendering.
fn number(v: f64) -> String {
    if v == 0.0 || !v.is_finite() || (1e-3..1e6).contains(&v.abs()) {
        format!("{}", (v * 1e4).round() / 1e4)
    } else {
        format!("{v:.3e}")
    }
}

/// Name of the register shown at a position, for a register size in bytes.
fn register_name(i: usize, word: u8) -> String {
    disasm::reg_name(REGISTERS[i], word)
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    c.next().map_or(String::new(), |f| f.to_uppercase().chain(c).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn spin(mut done: impl FnMut() -> bool) {
        let end = Instant::now() + Duration::from_secs(10);
        while !done() {
            assert!(Instant::now() < end, "timed out");
            glib::MainContext::default().iteration(false);
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn settle() {
        let start = Instant::now();
        spin(|| start.elapsed() > Duration::from_millis(400));
    }

    /// Save a picture of the window if `X86ISA_SCREENSHOT_DIR` is set.
    fn screenshot(w: &Window, name: &str) {
        let Some(dir) = std::env::var_os("X86ISA_SCREENSHOT_DIR") else { return };
        let paintable = gtk::WidgetPaintable::new(Some(&w.window));
        w.window.queue_draw();
        settle();
        let (width, height) = (w.window.width(), w.window.height());
        let snapshot = gtk::Snapshot::new();
        paintable.snapshot(&snapshot, width as f64, height as f64);
        // Nothing is drawn while the window is hidden or its display has no viewer.
        let Some(node) = snapshot.to_node() else { return eprintln!("{name}: nothing drawn") };
        let texture = w.window.renderer().unwrap().render_texture(node, None);
        texture.save_to_png(std::path::Path::new(&dir).join(name)).unwrap();
    }

    /// GTK is single threaded, so the whole walkthrough is one test. It needs a
    /// display and the GNU binutils, and does nothing without them.
    #[test]
    fn walkthrough() {
        if gtk::init().is_err() || asm::assemble("nop").is_err() {
            eprintln!("skipped: no display or no assembler");
            return;
        }
        let app = gtk::Application::builder().flags(gio::ApplicationFlags::NON_UNIQUE).build();
        app.register(gio::Cancellable::NONE).unwrap();
        let w = Window::new(&app);
        w.present();
        let act = |name: &str| WidgetExt::activate_action(&w.window, &format!("win.{name}"), None).unwrap();
        let reg = |name: &str| {
            let i = (0..17).find(|&i| register_name(i, w.word()) == name).unwrap();
            parse_hex(&w.registers[i].text()).unwrap()
        };
        let paused = || !w.session.borrow().as_ref().unwrap().is_running();

        act("assemble");
        assert_eq!(w.status.text(), "Assembled; ready to run");
        let start = reg("rip");
        for _ in 0..4 {
            act("step");
        }
        assert_eq!((reg("rbx"), reg("r12"), reg("r13")), (0, 1, 20));
        let call = reg("rip");
        act("step-over");
        spin(paused);
        assert_eq!(reg("rip"), call + 5);
        assert_eq!(buffer_text(&w.console), "0\n");

        w.toggle_breakpoint(call);
        act("run");
        spin(paused);
        assert_eq!(reg("rip"), call);
        assert!(w.status.text().starts_with("Breakpoint"));
        screenshot(&w, "breakpoint.png");

        let rdi = (0..17).find(|&i| register_name(i, 8) == "rdi").unwrap();
        w.registers[rdi].set_text("0x2a");
        w.registers[rdi].emit_activate();
        w.toggle_breakpoint(call);
        act("run");
        spin(paused);
        let out = buffer_text(&w.console);
        assert!(out.starts_with("0\n42\n1\n2\n3\n5\n") && out.ends_with("\n4181\n"), "{out}");
        assert_eq!(w.status.text(), "Program exited with code 0");
        w.memory_address.set_text("buffer_end");
        w.memory_address.emit_activate();
        let symbols = w.session.borrow().as_ref().unwrap().program.symbols.clone();
        let end = symbols.iter().find(|(_, n)| *n == "buffer_end").unwrap().0;
        assert_eq!(w.memory_base.get(), end & !15);

        act("reset");
        assert_eq!(buffer_text(&w.console), "");
        assert_eq!(reg("rip"), start);

        // An endless loop must leave the interface responsive and pausable.
        w.source.buffer().set_text("loop: inc rax\n jmp loop");
        act("assemble");
        act("run");
        settle();
        act("run");
        assert!(paused());
        assert!(reg("rax") > 100_000);

        // Reading the console blocks the program, not the window.
        w.source.buffer().set_text(include_str!("../../../examples/echo.s"));
        act("assemble");
        act("run");
        spin(|| w.status.text() == "Waiting for input");
        w.input.set_text("hello");
        w.input.emit_activate();
        spin(|| buffer_text(&w.console).ends_with("HELLO\n"));
        act("end-input");
        spin(paused);
        assert_eq!(w.status.text(), "Program exited with code 0");
        screenshot(&w, "echo.png");

        // 32-bit programs have fewer and smaller registers.
        w.source.buffer().set_text(include_str!("../../../examples/hello32.s"));
        act("assemble");
        act("step");
        act("step");
        assert_eq!(reg("ecx"), 20);
        assert_eq!(w.registers[0].text(), "00000000");
        let r8 = REGISTERS.iter().position(|&n| n == 8).unwrap();
        assert!(!WidgetExt::is_visible(&w.registers[r8]));
        screenshot(&w, "32bit.png");
        act("run");
        spin(paused);
        assert_eq!(buffer_text(&w.console), "2 to the 20th is 01048576\n");

        w.source.buffer().set_text("nop\nnop\nbogus r1\n");
        act("assemble");
        assert!(w.status.text().starts_with("Assembly failed"));
        settle();
        assert_eq!(w.position.text(), "Line 3");
        w.window.destroy();
    }
}
