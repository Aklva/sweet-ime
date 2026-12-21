use std::cell::RefCell;
use std::rc::Rc;

use windows::System::{DispatcherQueue, DispatcherQueueController};
use windows::Win32::Foundation::HWND;
use windows::Win32::System::WinRT::{
    CreateDispatcherQueueController, DQTAT_COM_NONE, DQTYPE_THREAD_CURRENT, DispatcherQueueOptions,
};
use windows_core::Result;
// Share the effect implementation while keeping dispatcher lifetime local to each host.
#[path = "../../windows-common/blur.rs"]
mod blur;
pub(super) use blur::BlurComposition;

pub(super) fn custom_blur(hwnd: HWND, deviation: f32) -> Result<BlurComposition> {
    blur::custom_blur(hwnd, deviation, |step, error| {
        crate::debug_log!("acrylic: {step}: {error}")
    })
}

thread_local! {
    // Keep one thread-owned queue alive for the thread's lifetime so rapid
    // reopen never acquires a queue mid-shutdown and thread teardown does not
    // shut down WinRT queues under the OS loader lock.
    static OWNED_QUEUE: std::mem::ManuallyDrop<RefCell<Option<Rc<BlurQueue>>>> =
        const { std::mem::ManuallyDrop::new(RefCell::new(None)) };
}

pub(super) struct BlurQueue(#[allow(dead_code)] DispatcherQueueController);

impl BlurQueue {
    pub(super) fn acquire() -> Result<Option<Rc<Self>>> {
        if let Some(queue) = OWNED_QUEUE.with(|queue| queue.borrow().clone()) {
            return Ok(Some(queue));
        }
        if DispatcherQueue::GetForCurrentThread().is_ok() {
            // The TSF host owns this queue.
            return Ok(None);
        }
        let controller = unsafe {
            CreateDispatcherQueueController(DispatcherQueueOptions {
                dwSize: std::mem::size_of::<DispatcherQueueOptions>() as u32,
                threadType: DQTYPE_THREAD_CURRENT,
                apartmentType: DQTAT_COM_NONE,
            })?
        };
        let queue = Rc::new(Self(controller));
        OWNED_QUEUE.with(|owned| owned.replace(Some(queue.clone())));
        Ok(Some(queue))
    }
}
