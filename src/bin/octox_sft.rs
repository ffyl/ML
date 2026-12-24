fn main() {
    if let Err(error) =
        octox::sft::cli::run_sft_args(std::env::args().skip(1).collect())
    {
        eprintln!("octox_sft failed: {error}");
        std::process::exit(1);
    }
}
