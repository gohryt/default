use crate::{pipeline_cache::header_matches, vk};

/// A device the test blobs claim to be from.
fn properties() -> vk::PhysicalDeviceProperties {
    vk::PhysicalDeviceProperties {
        vendor_id: 0x1002,
        device_id: 0x747e,
        pipeline_cache_uuid: [7; 16],
        ..Default::default()
    }
}

/// A well-formed `VkPipelineCacheHeaderVersionOne` for [`properties`].
fn valid_header() -> Vec<u8> {
    let mut data = Vec::new();
    data.extend_from_slice(&32u32.to_le_bytes()); // header length
    data.extend_from_slice(&1u32.to_le_bytes()); // HEADER_VERSION_ONE
    data.extend_from_slice(&0x1002u32.to_le_bytes()); // vendor
    data.extend_from_slice(&0x747eu32.to_le_bytes()); // device
    data.extend_from_slice(&[7; 16]); // pipelineCacheUUID
    data
}

#[test]
fn a_matching_header_is_accepted() {
    assert!(header_matches(&valid_header(), &properties()));
}

#[test]
fn foreign_or_damaged_blobs_are_rejected() {
    let properties = properties();

    assert!(!header_matches(&[], &properties), "empty file");
    assert!(
        !header_matches(&valid_header()[..16], &properties),
        "truncated header"
    );

    let mut wrong_device = valid_header();
    wrong_device[12] = 0xff; // deviceID
    assert!(
        !header_matches(&wrong_device, &properties),
        "another device's blob"
    );

    let mut wrong_uuid = valid_header();
    wrong_uuid[20] ^= 0xff;
    assert!(
        !header_matches(&wrong_uuid, &properties),
        "another driver build's blob"
    );
}
