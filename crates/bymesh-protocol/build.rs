fn main() {
    let protoc = protoc_bin_vendored::protoc_bin_path().expect("vendored protoc is available");
    // Build scripts run in isolation; vendored `protoc` avoids depending on a
    // global installation in development or CI.
    unsafe { std::env::set_var("PROTOC", protoc) };
    tonic_build::configure()
        .build_server(true)
        .build_client(true)
        .compile_protos(&["../../proto/bymesh.proto"], &["../../proto"])
        .expect("failed to compile the protobuf protocol");
}
