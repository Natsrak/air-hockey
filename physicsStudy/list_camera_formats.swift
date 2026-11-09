// Read native device formats without starting a capture or changing its mode.
import AVFoundation
import CoreMedia
import Foundation

let devices = AVCaptureDevice.devices(for: .video)
for (index, device) in devices.enumerated() {
    print("DEVICE \(index): \(device.localizedName) id=\(device.uniqueID)")
    for (formatIndex, format) in device.formats.enumerated() {
        let dimensions = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
        let subtype = CMFormatDescriptionGetMediaSubType(format.formatDescription)
        let bytes = [24, 16, 8, 0].map { UInt8((subtype >> $0) & 255) }
        let fourcc = String(bytes: bytes, encoding: .ascii) ?? String(subtype)
        let ranges = format.videoSupportedFrameRateRanges.map { "\($0.minFrameRate)-\($0.maxFrameRate)" }.joined(separator: ", ")
        print("  format \(formatIndex): \(dimensions.width)x\(dimensions.height) subtype=\(fourcc) fps=[\(ranges)]")
    }
}
