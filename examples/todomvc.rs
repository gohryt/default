//! TodoMVC — the canonical small app: add, toggle, delete, and filter a list of
//! todos. Exercises a *dynamic* list (one reactive row per todo, rebuilt from
//! state each frame — so an index captured for delete/toggle can never go stale),
//! text input, and the [`segmented`] filter (a `default-components` widget, not
//! hardcoded here). Horizontal rows use the [`row`] core primitive.
//!
//! Run with: `cargo run --bin todomvc`

use anyhow::Result;
use default_2d::{
    Input, Shell, WindowConfig,
    reactive::{
        AnyView, UpdateCx, Widget, background, boxed, column, label, padding, row, sized, spacer,
    },
};
use default_components::{Theme, button, checkbox, segmented, text_input};
use default_draw::Vec2;
#[cfg(unix)]
use default_wayland_gpu::{NoScene, Runtime, run};
#[cfg(windows)]
use default_windows_gpu::{NoScene, Runtime, run};

struct Todo {
    text: String,
    done: bool,
}

struct App {
    todos: Vec<Todo>,
    draft: String,
    /// 0 = All, 1 = Active, 2 = Completed.
    filter: usize,
    theme: Theme,
    debug: default_examples::ExampleDebug,
}

impl App {
    fn new(waker: default_2d::Waker) -> Self {
        Self {
            todos: vec![
                Todo {
                    text: "learn the reactive core".into(),
                    done: true,
                },
                Todo {
                    text: "build TodoMVC".into(),
                    done: false,
                },
                Todo {
                    text: "compare with iced/slint".into(),
                    done: false,
                },
            ],
            draft: String::new(),
            filter: 0,
            theme: Theme::default(),
            debug: default_examples::ExampleDebug::new(waker),
        }
    }

    fn add(&mut self) {
        let text = self.draft.trim();
        if !text.is_empty() {
            self.todos.push(Todo {
                text: text.to_string(),
                done: false,
            });
            self.draft.clear();
        }
    }

    /// Whether a todo passes the active filter.
    fn shown(&self, done: bool) -> bool {
        matches!((self.filter, done), (0, _) | (1, false) | (2, true))
    }
}

impl Widget for App {
    type View = Box<dyn AnyView<App>>;

    fn tick(&mut self, _input: &Input, cx: &mut UpdateCx) {
        for command in self.debug.update(cx) {
            match command {
                default_debug::DebugCommand::Reset => {
                    self.todos = vec![
                        Todo {
                            text: "learn the reactive core".into(),
                            done: true,
                        },
                        Todo {
                            text: "build TodoMVC".into(),
                            done: false,
                        },
                        Todo {
                            text: "compare with iced/slint".into(),
                            done: false,
                        },
                    ];
                    self.draft.clear();
                    self.filter = 0;
                }
                default_debug::DebugCommand::AddTodo(text) => {
                    if !text.is_empty() {
                        self.todos.push(Todo { text, done: false });
                    }
                }
                default_debug::DebugCommand::ToggleTodo(index) => {
                    if let Some(todo) = self.todos.get_mut(index) {
                        todo.done = !todo.done;
                    }
                }
                default_debug::DebugCommand::DeleteTodo(index) => {
                    if index < self.todos.len() {
                        self.todos.remove(index);
                    }
                }
                default_debug::DebugCommand::SetTodoFilter(filter) if filter <= 2 => {
                    self.filter = filter;
                }
                _ => {}
            }
        }
    }

    fn view(&self) -> Self::View {
        let theme = self.theme;

        // A single full-width input — Enter adds (canonical TodoMVC; no Add button
        // to overflow the row). `field` fills the available width on its own.
        let add = text_input(theme, self.draft.clone(), |app: &mut App, val| {
            app.draft = val
        })
        .on_submit(|app: &mut App| app.add());

        // One reactive row per *shown* todo, indexed into the live `todos` — the
        // index is captured per row but read against current state when clicked, so
        // it never points at the wrong (or a removed) todo.
        let items: Vec<_> = self
            .todos
            .iter()
            .enumerate()
            .filter(|(_, todo)| self.shown(todo.done))
            .map(|(i, todo)| {
                // checkbox on the left, delete on the far right — the spacer absorbs
                // the (varying) checkbox width, so the deletes line up in a column.
                row((
                    checkbox(theme, todo.text.clone(), todo.done, move |app: &mut App| {
                        app.todos[i].done = !app.todos[i].done;
                    }),
                    spacer(),
                    button(theme, "×", move |app: &mut App| {
                        app.todos.remove(i);
                    }),
                ))
                .center()
            })
            .collect();

        let left = self.todos.iter().filter(|t| !t.done).count();

        // The filter sits above the list it scopes.
        let filter = segmented(
            theme,
            ["All", "Active", "Completed"],
            self.filter,
            |app: &mut App, i| {
                app.filter = i;
            },
        );

        // Footer below the list: the remaining count, and clear-completed pushed right.
        let footer = row((
            label(format!("{left} item(s) left"), theme.muted),
            spacer(),
            button(theme, "clear completed", |app: &mut App| {
                app.todos.retain(|t| !t.done);
            }),
        ))
        .center();

        boxed(background(
            theme.background,
            padding(
                20.0,
                column((
                    label("todos", theme.ink),
                    label("what needs to be done?  (press Enter to add)", theme.muted),
                    add,
                    sized(Vec2::new(0.0, 14.0), spacer()),
                    filter,
                    column(items),
                    footer,
                )),
            ),
        ))
    }
}

fn main() -> Result<()> {
    default_examples::init_tracing();

    let waker = default_2d::Waker::new();
    let runtime = Runtime::new()?;
    run(
        runtime,
        vec![(
            Shell::reactive(App::new(waker.clone())),
            WindowConfig::new("TodoMVC"),
        )],
        None,
        None,
        Some(waker),
        NoScene,
    )
}
