    namespace Projekt___testowanie_i_optymalizacja
{
    using Projekt___testowanie_i_optymalizacja.Data;
    using Projekt___testowanie_i_optymalizacja.Models;
    using Projekt___testowanie_i_optymalizacja.Training;
    using System.Diagnostics;
    using TorchSharp;

    internal class Program
    {
        

        static void Main(string[] args)
        {
            try
            {
                string datasetPath =
                    @"C:\Users\marty\source\repos\Projekt-CNN\Dataset";

                Console.WriteLine("========== FOOD VISION ==========");

                // Wczytanie danych
                var dataset = new FoodDataset(datasetPath);

                dataset.PrintStatistics();

                var samples = dataset.LoadSamples("training");

                // Ustawienie ziarna losowego
                torch.manual_seed(42);

                // Utworzenie modelu od zera
                using var model = new ResNet50(11);

                model.to(torch.CPU);

                // Batch Loader
                var batchLoader = new FoodBatchLoader(dataset);

                // Trainer
                var trainer = new ResNetTrainer(
                    model,
                    batchLoader,
                    batchSize: 2,
                    imageSize: 64,
                    learningRate: 0.001
                );

                Console.WriteLine("\n========== TRAINING TEST ==========");
                Console.WriteLine("Model: ResNet50");
                Console.WriteLine("Device: CPU");
                Console.WriteLine("Batch size: 2");
                Console.WriteLine("Image size: 64x64");
                Console.WriteLine("Epochs: 1 batch");

                Stopwatch stopwatch = Stopwatch.StartNew();

                float loss = trainer.TrainOneBatch(samples);

                stopwatch.Stop();

                Console.WriteLine($"\nLoss: {loss:F4}");
                Console.WriteLine(
                    $"Czas treningu: {stopwatch.Elapsed.TotalSeconds:F2} s");

                Console.WriteLine("\nTrening zakonczony!");
            }
            catch (Exception ex)
            {
                Console.WriteLine("\nBLAD:");
                Console.WriteLine(ex);
            }

            Console.WriteLine("\nNacisnij dowolny klawisz...");
            Console.ReadKey();
        }
    }
}
