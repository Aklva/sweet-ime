use std::sync::Mutex;
use windows::Foundation::{IPropertyValue, PropertyValue};
use windows::Graphics::Effects::{
    IGraphicsEffect, IGraphicsEffect_Impl, IGraphicsEffectSource, IGraphicsEffectSource_Impl,
};
use windows::UI::Composition::Desktop::DesktopWindowTarget;
use windows::UI::Composition::{CompositionEffectSourceParameter, Compositor};
use windows::Win32::Foundation::{E_INVALIDARG, HWND};
use windows::Win32::Graphics::Direct2D::Common::D2D1_BORDER_MODE_HARD;
use windows::Win32::Graphics::Direct2D::{
    CLSID_D2D1GaussianBlur, D2D1_GAUSSIANBLUR_OPTIMIZATION_BALANCED,
};
use windows::Win32::System::WinRT::Composition::ICompositorDesktopInterop;
use windows::Win32::System::WinRT::Graphics::Direct2D::{
    GRAPHICS_EFFECT_PROPERTY_MAPPING, IGraphicsEffectD2D1Interop, IGraphicsEffectD2D1Interop_Impl,
};
use windows_core::{AgileReference, GUID, HSTRING, Interface, PCWSTR, Result, implement};
use windows_numerics::Vector2;

#[implement(IGraphicsEffect, IGraphicsEffectSource, IGraphicsEffectD2D1Interop)]
struct GaussianBlur {
    name: Mutex<HSTRING>,
    source: AgileReference<IGraphicsEffectSource>,
    deviation: f32,
}

impl IGraphicsEffectSource_Impl for GaussianBlur_Impl {}

impl IGraphicsEffect_Impl for GaussianBlur_Impl {
    fn Name(&self) -> Result<HSTRING> {
        Ok(self.name.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    fn SetName(&self, name: &HSTRING) -> Result<()> {
        *self.name.lock().unwrap_or_else(|e| e.into_inner()) = name.clone();
        Ok(())
    }
}

impl IGraphicsEffectD2D1Interop_Impl for GaussianBlur_Impl {
    fn GetEffectId(&self) -> Result<GUID> {
        Ok(CLSID_D2D1GaussianBlur)
    }

    fn GetNamedPropertyMapping(
        &self,
        _: &PCWSTR,
        _: *mut u32,
        _: *mut GRAPHICS_EFFECT_PROPERTY_MAPPING,
    ) -> Result<()> {
        // All values are set by index, with no animatable properties.
        Err(E_INVALIDARG.into())
    }

    fn GetPropertyCount(&self) -> Result<u32> {
        Ok(3)
    }

    fn GetProperty(&self, index: u32) -> Result<IPropertyValue> {
        match index {
            0 => PropertyValue::CreateSingle(self.deviation),
            1 => PropertyValue::CreateUInt32(D2D1_GAUSSIANBLUR_OPTIMIZATION_BALANCED.0 as u32),
            2 => PropertyValue::CreateUInt32(D2D1_BORDER_MODE_HARD.0 as u32),
            _ => return Err(E_INVALIDARG.into()),
        }?
        .cast()
    }

    fn GetSourceCount(&self) -> Result<u32> {
        Ok(1)
    }

    fn GetSource(&self, index: u32) -> Result<IGraphicsEffectSource> {
        match index {
            0 => self.source.resolve(),
            _ => Err(E_INVALIDARG.into()),
        }
    }
}

pub(crate) struct BlurComposition {
    _target: DesktopWindowTarget,
    _compositor: Compositor,
}

pub(super) fn custom_blur(
    hwnd: HWND,
    deviation: f32,
    report: impl Fn(&str, &windows_core::Error),
) -> Result<BlurComposition> {
    // CreateBackdropBrush does not require DWMWA_USE_HOSTBACKDROPBRUSH.
    let compositor = Compositor::new().inspect_err(|error| report("create compositor", error))?;
    let desktop: ICompositorDesktopInterop = compositor.cast()?;
    let target = unsafe { desktop.CreateDesktopWindowTarget(hwnd, false) }
        .inspect_err(|error| report("create desktop window target", error))?;
    let parameter = HSTRING::from("Backdrop");
    let source: IGraphicsEffectSource =
        CompositionEffectSourceParameter::Create(&parameter)?.cast()?;
    let effect: IGraphicsEffect = GaussianBlur {
        name: Mutex::new(HSTRING::new()),
        source: AgileReference::new(&source)?,
        deviation,
    }
    .into();
    let brush = compositor.CreateEffectFactory(&effect)?.CreateBrush()?;
    brush.SetSourceParameter(&parameter, &compositor.CreateBackdropBrush()?)?;
    let visual = compositor.CreateSpriteVisual()?;
    visual.SetRelativeSizeAdjustment(Vector2 { x: 1.0, y: 1.0 })?;
    visual.SetBrush(&brush)?;
    target.SetRoot(&visual)?;
    Ok(BlurComposition {
        _target: target,
        _compositor: compositor,
    })
}
