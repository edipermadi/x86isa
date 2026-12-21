mod session;
mod window;

use gtk::{gio, glib, prelude::*};

fn main() -> glib::ExitCode {
    let app = gtk::Application::builder()
        .application_id("io.github.edipermadi.x86isa")
        .flags(gio::ApplicationFlags::HANDLES_OPEN | gio::ApplicationFlags::NON_UNIQUE)
        .build();
    app.connect_activate(|app| {
        window::Window::new(app).present();
    });
    app.connect_open(|app, files, _| {
        for file in files {
            let window = window::Window::new(app);
            window.present();
            window.open(file);
        }
    });
    app.run()
}
