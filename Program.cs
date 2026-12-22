    namespace Projekt___testowanie_i_optymalizacja
{
    using TorchSharp;

    internal class Program
    {
        

        static void Main(string[] args)
        {
            Console.WriteLine("Test biblioteki TorchSharp");

            using var tensor = TorchSharp.torch.rand(3, 3);

            Console.WriteLine("\nWygenerowany tensor:");
            Console.WriteLine(tensor);

            Console.WriteLine("\nTest zakonczony!");

        }
    }
}
