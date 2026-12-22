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
                string datasetPath = @"C:\Users\marty\source\repos\Projekt-CNN\Dataset";

                FoodDataset dataset = new FoodDataset(datasetPath);

                dataset.PrintStatistics();

                Console.WriteLine("\nBaza danych zaladowana poprawnie!");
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
