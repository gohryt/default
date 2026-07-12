use default_draw::Vec2;

use crate::client_point;

#[test]
fn mouse_message_coordinates_are_signed_and_scaled() {
    let x = -12i16;
    let y = 300i16;
    let packed = x as u16 as u32 | ((y as u16 as u32) << 16);

    assert_eq!(client_point(packed, 2.0), Vec2::new(-6.0, 150.0));
}
