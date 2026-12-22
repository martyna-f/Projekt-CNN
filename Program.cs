    namespace Projekt___testowanie_i_optymalizacja
{
    using Projekt___testowanie_i_optymalizacja.Data;
    using TorchSharp;

    internal class Program
    {
        

        static void Main(string[] args)
        {
            try
            {
                string datasetPath =
                    @"C:\Users\marty\source\repos\Projekt-CNN\Dataset";

                FoodDataset dataset = new FoodDataset(datasetPath);

                dataset.PrintStatistics();

                var samples = dataset.LoadSamples("training");

                var firstImage = samples[0];

                using var tensor = ImagePreprocessor.LoadImage(
                    firstImage.ImagePath,
                    224,
                    224,
                    normalize: false
                );

                Console.WriteLine("\n---------- IMAGE TEST ----------");
                Console.WriteLine($"Sciezka: {firstImage.ImagePath}");
                Console.WriteLine($"Etykieta: {firstImage.Label}");
                Console.WriteLine($"Tensor: {tensor}");
                Console.WriteLine("Przetwarzanie zdjecia zakonczone!");

            }
            catch (Exception ex)
            {
                Console.WriteLine("\nBLAD:");
                Console.WriteLine(ex.Message);
            }

            Console.WriteLine("\nNacisnij dowolny klawisz...");
            Console.ReadKey();

        }
    }
}
