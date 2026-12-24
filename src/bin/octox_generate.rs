fn main() {
    if let Err(error) =
        octox::sft::cli::run_generate_args(std::env::args().skip(1).collect())
    {
        eprintln!("octox_generate failed: {error}");
        std::process::exit(1);
    }
}
